import { useEffect, useReducer, useRef, useState } from 'react';
import { EVENT_NAMES, type Analysis, type EventName } from './analysisTypes.ts';
import { confirmResearchReview, draftProblem, eventPayload, fromAnalysis, markFrame, receiveAnalysis } from './manualEvents.ts';

import ResearchImport from './ResearchImport.tsx';
import { createPlaybackTimeline, navigateFrame, type PlaybackPosition } from './playbackTimeline.ts';

type Props = { analysis: Analysis; onSave: (payload: ReturnType<typeof eventPayload>) => Promise<Analysis>; onSeek: (seconds: number) => void; onReload: () => Promise<Analysis>; playback: PlaybackPosition | null };
const names: Record<string, string> = {
  backswing_duration_seconds: 'Address → Top', downswing_duration_seconds: 'Top → Impact', backswing_downswing_ratio: 'Backswing / downswing',
};
export default function EventReview({ analysis, onSave, onSeek, onReload, playback }: Props) {
  const [draft, setDraft] = useState(() => fromAnalysis(analysis));
  // EventReview is keyed by recording ID. Inspected PTS are immutable for that recording;
  // polling annotations must not revalidate the timeline or reset navigation/draft state.
  const [timeline] = useState(() => createPlaybackTimeline(analysis.video?.timestamps_seconds, analysis.video?.frame_count ?? 0));
  const [navigation, navigate] = useReducer(navigateFrame, { frame: analysis.events?.[0]?.frame_index ?? 0, following: true });
  const { frame, following } = navigation;
  const canonicalImage = useRef<HTMLImageElement>(null);
  const [eventName, setEventName] = useState<EventName>('Address');
  const [readyImage, setReadyImage] = useState('');
  const [imageError, setImageError] = useState('');
  const [imageAttempt, setImageAttempt] = useState(0);
  const [saving, setSaving] = useState(false);
  const [saveMessage, setSaveMessage] = useState('');
  const [saveError, setSaveError] = useState('');
  useEffect(() => { setDraft(previous => receiveAnalysis(previous, analysis)); }, [analysis]);
  const count = analysis.video?.frame_count ?? 0;
  const times = analysis.video?.timestamps_seconds ?? [];
  const sourceTimes = analysis.video?.source_timestamps_seconds ?? [];
  const imageUrl = `/api/analyses/${encodeURIComponent(analysis.id)}/frames/${frame}?attempt=${imageAttempt}`;
  const problem = draftProblem(draft, count);
  const marks = eventPayload(draft).events;
  const currentPlayback = playback?.recordingId === analysis.id ? playback : null;
  const clockAvailable = currentPlayback?.clockOffset !== null && currentPlayback?.clockOffset !== undefined;
  const playbackFrame = clockAvailable ? timeline?.frameAt(currentPlayback?.seconds ?? null) ?? null : null;
  const playbackBusy = !!currentPlayback && (currentPlayback.playing || currentPlayback.seeking);
  useEffect(() => {
    // Keep at most one automatic PNG request in flight; remember the newest cursor
    // while it loads, then catch up. Manual selection always bypasses following.
    if (!following || playbackFrame === null || playbackFrame === frame || (readyImage !== imageUrl && !imageError)) return;
    navigate({ type: 'playback', frame: playbackFrame }); setImageError('');
  }, [following, playbackFrame, frame, readyImage, imageUrl, imageError]);
  function selectFrame(index: number) {
    if (!Number.isInteger(index) || index < 0 || index >= count) return;
    navigate({ type: 'manual', frame: index }); setImageError('');
    // Only explicit manual navigation seeks video. Playback-follow effects never seek.
    onSeek(times[index]);
  }
  async function save() {
    if (saving || problem || !draft.dirty) return;
    setSaving(true); setSaveError(''); setSaveMessage('');
    try {
      const result = await onSave(eventPayload(draft));
      setDraft(fromAnalysis(result));
      setSaveMessage(`Saved revision ${result.annotation_revision ?? 0}. Timing was recomputed from your marked frames.`);
    } catch (error) { setSaveError((error as Error).message); }
    finally { setSaving(false); }
  }
  async function reloadSaved() {
    if (saving) return;
    setSaving(true); setSaveError('');
    try {
      const result = await onReload();
      setDraft(fromAnalysis(result));
      setSaveMessage('Reloaded saved events. Your unsaved marks were discarded.');
    } catch (error) { setSaveError((error as Error).message); }
    finally { setSaving(false); }
  }
  if (!analysis.video?.sha256) return <section className="manual-review card"><h2>Manual event review</h2><p>This older upload has no recording fingerprint. Upload it again to mark frames and export their evidence.</p></section>;
  return <section className="manual-review card" aria-label="Manual swing event review">
    <div className="manual-heading"><div><p className="eyebrow">{draft.research ? 'RESEARCH DRAFT · REVIEW REQUIRED' : 'YOUR MARKED FRAMES'}</p><h2>Build a swing timeline</h2></div><span className="badge">{draft.research ? 'Proposed draft' : 'Manual'} · {marks.length}/8 marked</span></div>
    <p className="manual-intro">{draft.research ? 'Review every proposed event using the decoded frames. Correct or remove unsuitable marks before confirming and saving your choices.' : 'Find an event in the decoded frame below, then mark it. These are your annotations, not automatic detections.'}</p>
    <ResearchImport draft={draft} count={count} disabled={saving} onApply={value => { setDraft(value); setSaveMessage('Research proposals loaded into an unsaved draft. Review the canonical frames and correct any mistakes.'); setSaveError(''); }} />
    {draft.research && <div className="research-notice" role="status"><strong>Unsaved research proposals require your review.</strong><p>{draft.research.warning}</p><p>Scores are uncalibrated and background may dominate. Peaks can repeat or occur out of order. No automatic timing, accuracy or coaching is established.</p><p>Research file checksum: <code>{draft.research.expected_sha256}</code></p></div>}
    <div className="canonical-frame">
      <img ref={canonicalImage} key={imageUrl} src={imageUrl} alt={`Decoded frame ${frame + 1} of your recording`} onLoad={event => { if (event.currentTarget !== canonicalImage.current) return; setReadyImage(imageUrl); setImageError(''); }} onError={event => { if (event.currentTarget !== canonicalImage.current) return; setReadyImage(''); setImageError('This decoded frame could not be verified. Reload the recording, or upload it again.'); }} />
      <div><strong>Frame {frame + 1} of {count}</strong><span>{times[frame]?.toFixed(6)} s from first frame</span></div>
    </div>
    <p className="frame-limitation">Video timing and orientation may differ from decoded frames. Following and video seeking are approximate; the decoded frame is your annotation evidence.</p>
    {imageError && <p className="event-error" role="alert">{imageError} <button type="button" onClick={() => { setImageAttempt(value => value + 1); setImageError(''); }}>Retry frame</button></p>}
    <label className="research-confirm"><input type="checkbox" checked={following} disabled={saving || !timeline || !clockAvailable} onChange={event => navigate({ type: event.target.checked ? 'follow' : 'manual', frame: event.target.checked ? playbackFrame : frame })} /><span>Follow video (approximate){!following && ' · Frame pinned'}</span></label>
    {!timeline && <p className="event-error" role="status">Video following is unavailable because the recording timestamps could not be verified.</p>}
    {timeline && !clockAvailable && <p className="frame-limitation" role="status">{currentPlayback ? 'Video timing could not be matched. Following and preview seeking are unavailable.' : 'Waiting for video timing before following or preview seeking.'} You can still review and mark decoded frames.</p>}
    {playbackBusy && <p className="frame-limitation">Pause the video and wait for seeking to finish before marking an event.</p>}
    <fieldset className="frame-controls" disabled={saving}>
      <label htmlFor={`frame-${analysis.id}`}>Review frame</label>
      <input id={`frame-${analysis.id}`} type="range" min="0" max={Math.max(0, count - 1)} step="1" value={frame} onChange={event => selectFrame(Number(event.target.value))} aria-valuetext={`Frame ${frame + 1}, ${times[frame]?.toFixed(3)} seconds`} />
      <div className="frame-navigation"><button type="button" className="button subtle" disabled={frame === 0} onClick={() => selectFrame(frame - 1)}>← Previous</button><label>Frame number<input type="number" min="1" max={count} step="1" value={frame + 1} onChange={event => selectFrame(Number(event.target.value) - 1)} /></label><button type="button" className="button subtle" disabled={frame === count - 1} onClick={() => selectFrame(frame + 1)}>Next →</button></div>
      <div className="mark-controls"><label>Event<select value={eventName} onChange={event => setEventName(event.target.value as EventName)}>{EVENT_NAMES.map(name => <option key={name}>{name}</option>)}</select></label><button type="button" className="button primary" disabled={playbackBusy || readyImage !== imageUrl || !!imageError || draft.conflict} onClick={() => { setDraft(previous => markFrame(previous, eventName, frame)); setSaveMessage(''); }}>Mark {eventName}</button></div>
    </fieldset>
    <ol className="event-markers" aria-label="Swing event markers">{EVENT_NAMES.map(name => {
      const index = draft.frames[name];
      return <li key={name} className={index === undefined ? '' : 'marked'}><button type="button" disabled={saving || index === undefined} aria-current={index === frame ? 'true' : undefined} onClick={() => { if (index !== undefined) selectFrame(index); }}><strong>{name}</strong><span>{index === undefined ? 'Not marked' : `${draft.research ? 'Draft frame' : 'Frame'} ${index + 1} · ${times[index]?.toFixed(3)} s`}</span></button>{index !== undefined && <button type="button" className="clear-event" disabled={saving || draft.conflict} aria-label={`Clear ${name}`} onClick={() => { setDraft(previous => markFrame(previous, name, null)); setSaveMessage(''); }}>×</button>}</li>;
    })}</ol>
    {draft.research && <label className="research-confirm"><input type="checkbox" checked={draft.research.confirmed} disabled={saving || draft.conflict} onChange={event => setDraft(previous => confirmResearchReview(previous, event.target.checked))} /><span>I reviewed the canonical frames and corrected or removed unsuitable proposals. Save the remaining marks as my confirmed manual annotations. Any edit requires confirmation again.</span></label>}
    <div className="event-save"><button type="button" className="button primary" disabled={!draft.dirty || !!problem || saving} onClick={() => void save()}>{saving ? 'Saving…' : 'Save marked events'}</button><span>{draft.dirty ? 'Unsaved changes' : `Saved revision ${draft.revision}`}</span>{draft.conflict && <button type="button" className="button subtle" disabled={saving} onClick={() => void reloadSaved()}>Reload saved events</button>}</div>
    {(problem || saveError) && <p className="event-error" role="alert">{saveError || problem} {saveError && <button type="button" disabled={saving} onClick={() => void reloadSaved()}>Discard draft and reload saved events</button>}</p>}
    {saveMessage && <p className="save-message" role="status">{saveMessage}</p>}
    <div className="manual-measurements"><p className="eyebrow">RECORDING-TIME MEASUREMENTS</p><h3>Timing from saved marks</h3>{(analysis.measurements ?? []).length ? <dl>{analysis.measurements?.map(value => <div key={value.name}><dt>{names[value.name] ?? value.name}</dt><dd>{value.value.toFixed(3)} {value.unit === 'seconds' ? 's' : 'ratio'}</dd></div>)}</dl> : <p>Save Address, Top and Impact to calculate backswing time, downswing time and their ratio.</p>}<p>Manual event timing is unvalidated. Slow motion or speed ramps can change recording time and tempo. No ideal ratio or practice advice is inferred.</p></div>
    <details className="annotation-provenance"><summary>Annotation evidence · revision {analysis.annotation_revision ?? 0}</summary><p>Time values come from decoded presentation timestamps, not estimated frame rate. Current frame native timestamp: {sourceTimes[frame]?.toFixed(6) ?? 'Unavailable'} s.</p><p>{analysis.annotation_history?.length ?? 0} saved revision(s). Changes remain marked as manual in the local report.</p>{analysis.annotation_history?.some(entry => entry.research_origin) && <p>Research proposal origins and your confirmed frames are preserved in revision history and the local report. Confirmation does not validate model accuracy.</p>}</details>
  </section>;
}
