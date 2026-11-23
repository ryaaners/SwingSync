/** Browser seconds are only an approximate cursor over canonical relative PTS. */
export type PlaybackPosition = { recordingId: string; seconds: number | null; clockOffset: number | null; playing: boolean; seeking: boolean };
export type PlaybackTimeline = { frameAt: (seconds: number | null) => number | null };

/** Validate/copy once per inspected recording; each lookup is O(log n), never FPS/nearest-frame. */
export function createPlaybackTimeline(timestamps: unknown, frameCount: number): PlaybackTimeline | null {
  if (!Number.isInteger(frameCount) || frameCount < 1 || !Array.isArray(timestamps)
      || timestamps.length !== frameCount || timestamps[0] !== 0) return null;
  const times: number[] = [];
  for (const timestamp of timestamps) {
    if (typeof timestamp !== 'number' || !Number.isFinite(timestamp)
        || (times.length > 0 && timestamp <= times[times.length - 1])) return null;
    times.push(timestamp);
  }
  Object.freeze(times);
  return Object.freeze({ frameAt(seconds: number | null) {
    if (typeof seconds !== 'number' || !Number.isFinite(seconds)) return null;
    // Explicit endpoint clamps; inside the timeline, frame i owns [PTS_i, PTS_i+1).
    if (seconds <= times[0]) return 0;
    if (seconds >= times[times.length - 1]) return times.length - 1;
    let low = 0, high = times.length - 1;
    while (low + 1 < high) {
      const middle = Math.floor((low + high) / 2);
      if (times[middle] <= seconds) low = middle; else high = middle;
    }
    return low;
  } });
}


export type PlaybackClock = { offsetFor: (browserDuration: number, browserTime: number) => number | null };
type ClockEvidence = { frame_count?: number; timestamps_seconds?: unknown; source_timestamps_seconds?: unknown; source_start_seconds?: number; duration_seconds?: number };

// A four-ULP allowance covers the small number of floating-point additions and
// subtractions at evidence boundaries. It is not a frame/time tolerance.
function sameWithinRoundoff(a: number, b: number): boolean {
  if (a === b) return true;
  if (!Number.isFinite(a) || !Number.isFinite(b)) return false;
  const view = new DataView(new ArrayBuffer(8));
  const sign = 1n << 63n, mask = (1n << 64n) - 1n;
  const ordered = (value: number) => {
    view.setFloat64(0, value);
    const bits = view.getBigUint64(0);
    return bits & sign ? (~bits & mask) : bits | sign;
  };
  const distance = ordered(a) - ordered(b);
  return distance >= -4n && distance <= 4n;
}
function inside(value: number, low: number, high: number): boolean {
  return Number.isFinite(value) && Number.isFinite(low) && Number.isFinite(high)
    && (value >= low || sameWithinRoundoff(value, low))
    && (value <= high || sameWithinRoundoff(value, high));
}

/** Admit only a unique zero-based or native-origin browser clock. Other clocks
 * remain unavailable; matching endpoints does not prove frame-exact playback. */
export function createPlaybackClock(video: ClockEvidence | undefined): PlaybackClock | null {
  if (!video || !createPlaybackTimeline(video.timestamps_seconds, video.frame_count ?? 0)) return null;
  const relative = video.timestamps_seconds as number[];
  const native = video.source_timestamps_seconds;
  const origin = video.source_start_seconds, duration = video.duration_seconds;
  if (typeof origin !== 'number' || !Number.isFinite(origin)
      || typeof duration !== 'number' || !Number.isFinite(duration) || duration <= 0
      || !Array.isArray(native) || native.length !== relative.length
      || !sameWithinRoundoff(native[0], origin)
      || !inside(relative[relative.length - 1], 0, duration)) return null;
  for (let index = 0; index < native.length; index += 1) {
    if (typeof native[index] !== 'number' || !Number.isFinite(native[index])
        || (index > 0 && native[index] <= native[index - 1])
        || !sameWithinRoundoff(native[index] - origin, relative[index])) return null;
  }
  const last = relative[relative.length - 1];
  const candidates = origin === 0 ? [0] : [0, origin];
  return Object.freeze({ offsetFor(browserDuration: number, browserTime: number) {
    if (typeof browserDuration !== 'number' || !Number.isFinite(browserDuration) || browserDuration <= 0
        || typeof browserTime !== 'number' || !Number.isFinite(browserTime)) return null;
    // The media end may be the final PTS or include its duration. No inferred FPS.
    const matches = candidates.filter(offset => inside(browserDuration, offset + last, offset + duration));
    if (matches.length !== 1) return null;
    const offset = matches[0];
    // Refuse transient metadata whose clock extent cannot contain the live cursor.
    return inside(browserTime, offset, offset + duration) ? offset : null;
  } });
}

/** Reject callbacks/timers from replaced elements, even when reopening the same recording. */
export function isCurrentPlaybackSource(recordingId: string, selectedId: string | null, source: unknown, currentSource: unknown): boolean {
  return recordingId === selectedId && source != null && source === currentSource;
}

export type FrameNavigation = { frame: number; following: boolean };
export type FrameNavigationAction = { type: 'manual' | 'follow' | 'playback'; frame: number | null };
export function navigateFrame(state: FrameNavigation, action: FrameNavigationAction): FrameNavigation {
  const valid = action.frame !== null && Number.isInteger(action.frame) && action.frame >= 0;
  if (action.type === 'manual') return valid ? { frame: action.frame!, following: false } : state;
  if (action.type === 'follow') return { frame: valid ? action.frame! : state.frame, following: true };
  if (!state.following || !valid || action.frame === state.frame) return state;
  return { frame: action.frame!, following: true };
}
