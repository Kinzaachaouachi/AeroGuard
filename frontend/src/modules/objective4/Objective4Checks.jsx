import React, { useEffect, useRef, useState } from 'react';
import { Activity, AlertTriangle, ArrowRight, AudioLines, Image as ImageIcon, Layers3, Upload } from 'lucide-react';
import { api } from '../../shared/api/client.js';
import { Card, ErrorMessage, PageIntro } from '../../shared/components/index.js';
import { createObjective4Form, validateObjective4Video } from './requests.js';
import './objective4.css';

const ACTIVE_STATUSES = ['queued', 'running'];
const VALID_STATUSES = [...ACTIVE_STATUSES, 'completed', 'failed'];

export default function Objective4Checks() {
  const [video, setVideo] = useState(null);
  const [job, setJob] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [pollError, setPollError] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [pollRetry, setPollRetry] = useState(0);
  const [previewError, setPreviewError] = useState('');
  const [videoUrl, setVideoUrl] = useState('');
  const inputRef = useRef(null);
  const submitController = useRef(null);
  const generation = useRef(0);

  useEffect(() => {
    if (!video) {
      setVideoUrl('');
      return undefined;
    }
    const url = URL.createObjectURL(video);
    setVideoUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [video]);

  useEffect(() => () => {
    generation.current += 1;
    submitController.current?.abort();
  }, []);

  useEffect(() => {
    if (!job?.job_id || !ACTIVE_STATUSES.includes(job.status)) return undefined;
    let active = true;
    let timer;
    let controller;

    async function poll() {
      controller = new AbortController();
      try {
        const payload = await api(`/objective4/jobs/${encodeURIComponent(job.job_id)}`, {
          signal: controller.signal,
          timeoutMs: 20000,
        });
        if (!active) return;
        if (!VALID_STATUSES.includes(payload.status)) {
          throw new Error('The server returned an unrecognized analysis status.');
        }
        if (payload.status === 'completed' && (!payload.result || typeof payload.result !== 'object' || Array.isArray(payload.result))) {
          throw new Error('The analysis completed, but its results were missing or invalid.');
        }
        setJob({ ...payload, job_id: job.job_id });
        setPollError('');
        if (payload.status === 'completed') setResult(payload.result);
        else if (payload.status === 'failed') setError(payload.error || 'The video analysis could not be completed.');
        else timer = setTimeout(poll, 1500);
      } catch (requestError) {
        if (active && requestError.message !== 'The request was cancelled.') {
          setPollError(`${requestError.message} Status checks are paused.`);
        }
      }
    }

    poll();
    return () => {
      active = false;
      clearTimeout(timer);
      controller?.abort();
    };
  }, [job?.job_id, job?.status, pollRetry]);

  function resetAnalysis() {
    generation.current += 1;
    submitController.current?.abort();
    submitController.current = null;
    setSubmitting(false);
    setJob(null);
    setResult(null);
    setError('');
    setPollError('');
    setPreviewError('');
  }

  function selectVideo(file) {
    resetAnalysis();
    const validationMessage = validateObjective4Video(file);
    if (validationMessage) {
      setVideo(null);
      setError(validationMessage);
      if (inputRef.current) inputRef.current.value = '';
      return;
    }
    setVideo(file);
  }

  async function submitAnalysis() {
    if (!video || submitting || ACTIVE_STATUSES.includes(job?.status)) return;
    const requestGeneration = ++generation.current;
    const controller = new AbortController();
    submitController.current?.abort();
    submitController.current = controller;
    setSubmitting(true);
    setError('');
    setPollError('');
    setResult(null);
    setJob(null);

    try {
      const uploadTimeoutMs = Math.max(45000, Math.ceil(video.size / (512 * 1024)) * 1000 + 30000);
      const payload = await api('/objective4/analyze', {
        method: 'POST',
        body: createObjective4Form(video),
        signal: controller.signal,
        timeoutMs: uploadTimeoutMs,
      });
      if (requestGeneration !== generation.current) return;
      if (typeof payload.job_id !== 'string' || !payload.job_id) {
        throw new Error('The server did not return an analysis job identifier.');
      }
      if (!VALID_STATUSES.includes(payload.status)) {
        throw new Error('The server returned an unrecognized analysis status.');
      }
      setJob(payload);
      if (payload.status === 'completed') {
        if (!payload.result || typeof payload.result !== 'object' || Array.isArray(payload.result)) {
          throw new Error('The analysis completed, but its results were missing or invalid.');
        }
        setResult(payload.result);
      } else if (payload.status === 'failed') {
        setError(payload.error || 'The video analysis could not be completed.');
      }
    } catch (requestError) {
      if (requestGeneration === generation.current && requestError.message !== 'The request was cancelled.') {
        setError(requestError.message);
      }
    } finally {
      if (requestGeneration === generation.current) {
        setSubmitting(false);
        submitController.current = null;
      }
    }
  }

  function retryStatusCheck() {
    setPollError('');
    setPollRetry(value => value + 1);
  }

  const activeJob = ACTIVE_STATUSES.includes(job?.status);

  return <>
    <PageIntro eyebrow="AIRCRAFT MAINTENANCE · OBJECTIVE 4" title="Airplane A & B Checks" description="Upload a recorded aircraft video for model-assisted review of A and B check observations."/>
    <div className="objective4-safety-note"><AlertTriangle size={16}/><p>Model-generated observations require review by qualified maintenance personnel and do not replace approved maintenance procedures, inspection records, or airworthiness decisions.</p></div>
    <Card title="Recorded aircraft video" icon={Upload}>
      <div className={`objective4-upload-layout ${video && !result ? 'has-preview' : ''}`}>
        <div className="objective4-file-controls">
          <label className="objective4-upload" htmlFor="objective4-video">
            <span>Choose a recorded video</span>
            <input id="objective4-video" ref={inputRef} type="file" accept=".mp4,.mov,.mkv,.avi,.m4v,video/*" onChange={event => {
              const file = event.target.files?.[0];
              if (file) selectVideo(file);
            }}/>
            <small>MP4, MOV, MKV, AVI, or M4V · up to 250 MB</small>
          </label>
          {video && <div className="objective4-file-meta">
            <b title={video.name}>{video.name}</b>
            <span>{formatFileSize(video.size)}</span>
            <button className="button-outline" type="button" onClick={() => {
              selectVideo(null);
              if (inputRef.current) inputRef.current.value = '';
            }}>Remove video</button>
          </div>}
          {error && <ErrorMessage text={error}/>}
          <div className="objective4-submit">
            <p>The analysis service returns the observations for review; do not use model output as a maintenance release.</p>
            <button className="button-primary" disabled={!video || submitting || (activeJob && !pollError)} onClick={pollError ? retryStatusCheck : submitAnalysis}>
              {pollError ? 'Retry status check' : submitting ? 'Uploading video…' : activeJob ? 'Analysis in progress' : job?.status === 'failed' ? 'Run analysis again' : 'Analyze video'} <ArrowRight size={15}/>
            </button>
          </div>
        </div>
        {video && !result && <div className="objective4-preview">
          <div className="objective4-preview-heading"><b>Video preview</b><span>Review before analysis</span></div>
          {videoUrl && <video key={videoUrl} src={videoUrl} controls playsInline preload="metadata" onError={() => setPreviewError('This browser could not preview the selected video. You can still submit it for analysis.')}>Video preview is not supported by this browser.</video>}
          {previewError && <p className="objective4-inline-warning">{previewError}</p>}
        </div>}
      </div>
    </Card>
    {job && <Card title="Analysis progress" icon={Activity} className="objective4-progress-card">
      <div className="objective4-progress-summary" aria-live="polite">
        <span className={`objective4-status ${job.status}`}>{pollError ? 'Status check paused' : job.status === 'completed' ? 'Completed' : job.status === 'failed' ? 'Failed' : job.status === 'queued' ? 'Queued' : 'In progress'}</span>
        <span>{pollError ? 'The analysis job is recorded, but status updates need to be retried.' : job.progress || 'Waiting for an update from the analysis service.'}</span>
      </div>
      {pollError && <div className="objective4-poll-retry"><ErrorMessage text={pollError}/><button className="button-outline" type="button" onClick={retryStatusCheck}>Retry status check</button></div>}
    </Card>}
    {result && <Objective4Results result={result} fileName={video?.name}/>}
  </>;
}

export function Objective4Results({ result, fileName }) {
  const image = asRecord(result.image);
  const audio = asRecord(result.audio);
  const fusion = asRecord(result.fusion);
  const defects = asRecords(image.predicted_defects);
  const frames = asRecords(image.timeline);
  const segments = asRecords(audio.segments);
  const fusionScores = Array.isArray(fusion.mean_logits) ? fusion.mean_logits : [];
  const frameCount = asFiniteNumber(image.frames_analyzed);
  const segmentCount = asFiniteNumber(audio.segments_analyzed);
  const pairedSamples = asFiniteNumber(fusion.paired_samples);
  const noDefectsListed = defects.length === 0 || defects.every(item => item.label === 'no_defect');
  const visibleFrames = frames.slice(0, 100);
  const visibleSegments = segments.slice(0, 8);
  const additionalSegments = segments.slice(visibleSegments.length, 100);

  return <Card title="Analysis results" icon={Activity} className="objective4-results">
    <div className="objective4-report">
      <div className="objective4-report-heading">
        <div>
          <span className="objective4-report-kicker">PRELIMINARY MODEL OUTPUT</span>
          <h3>Video analysis overview</h3>
          <p>{fileName || 'Uploaded video'} · Review estimates against approved maintenance documentation.</p>
        </div>
        <span className="objective4-review-badge">Research use · Review required</span>
      </div>

      <div className="objective4-result-metrics" aria-label="Analysis totals">
        <ResultMetric label="Frames reviewed" value={formatCount(frameCount)} detail="Visual samples"/>
        <ResultMetric label="Audio segments" value={formatCount(segmentCount)} detail={audio.status === 'available' ? 'Engine-sound samples' : 'Audio branch status'}/>
        <ResultMetric label="Fusion pairs" value={formatCount(pairedSamples)} detail={fusion.status === 'unvalidated' ? 'Experimental only' : 'Not available'}/>
      </div>

      <div className="objective4-branches">
        <section className="objective4-branch" aria-labelledby="objective4-image-heading">
          <div className="objective4-branch-heading">
            <span className="objective4-branch-icon"><ImageIcon size={17}/></span>
            <div><h4 id="objective4-image-heading">Visual observations</h4><p>Frame-based surface estimates</p></div>
            <BranchStatus status={image.status}/>
          </div>
          {image.status === 'available' ? <>
            <p className="objective4-result-note">Labels are model estimates, not confirmed defects.</p>
            {noDefectsListed
              ? <div className="objective4-empty-result">No defect label passed the display threshold in the sampled frames.</div>
              : <div className="objective4-defect-list">{defects.map((item, index) => {
                const probability = asFiniteNumber(item.maximum_probability);
                return <article className="objective4-defect" key={`${item.label}-${index}`}>
                  <div className="objective4-defect-heading">
                    <b>{formatLabel(item.label)}</b>
                    <span>{formatPercent(probability)}</span>
                  </div>
                  <div className="objective4-confidence-track" role="img" aria-label={`Maximum model score ${formatPercent(probability)}`}>
                    <span style={{ width: `${confidenceWidth(probability)}%` }}/>
                  </div>
                  <small>Seen in {formatCount(asFiniteNumber(item.frames_observed))} sampled {asFiniteNumber(item.frames_observed) === 1 ? 'frame' : 'frames'}</small>
                </article>;
              })}</div>}
            {frames.length > 0 && <details className="objective4-result-details">
              <summary>View frame timeline · {frames.length} {frames.length === 1 ? 'sample' : 'samples'}</summary>
              <div className="objective4-frame-list">
                {visibleFrames.map((frame, index) => {
                  const predictions = asRecords(frame.predictions);
                  return <div className="objective4-frame-row" key={`${frame.timestamp_sec}-${index}`}>
                    <time>{formatTime(frame.timestamp_sec)}</time>
                    <span>{predictions.map(prediction => `${formatLabel(prediction.label)} · ${formatPercent(asFiniteNumber(prediction.probability))}`).join(' · ') || 'No label returned'}</span>
                  </div>;
                })}
              </div>
              {frames.length > visibleFrames.length && <p className="objective4-result-note">Showing the first {visibleFrames.length} samples.</p>}
            </details>}
          </> : <BranchUnavailable branch={image}/>}
        </section>

        <section className="objective4-branch" aria-labelledby="objective4-audio-heading">
          <div className="objective4-branch-heading">
            <span className="objective4-branch-icon"><AudioLines size={17}/></span>
            <div><h4 id="objective4-audio-heading">Engine audio</h4><p>Engine class and sound-pattern estimates</p></div>
            <BranchStatus status={audio.status}/>
          </div>
          {audio.status === 'available' ? <>
            <p className="objective4-result-note">Threshold flags are experimental audio estimates, not maintenance diagnoses.</p>
            <div className="objective4-segment-list">
              {visibleSegments.map((segment, index) => <AudioSegment key={`${segment.start_sec}-${index}`} segment={segment}/>)}
            </div>
            {segments.length > visibleSegments.length && <details className="objective4-result-details">
              <summary>View {segments.length - visibleSegments.length} additional audio {segments.length - visibleSegments.length === 1 ? 'segment' : 'segments'}</summary>
              <div className="objective4-segment-list">
                {additionalSegments.map((segment, index) => <AudioSegment key={`${segment.start_sec}-${index + visibleSegments.length}`} segment={segment}/>)}
              </div>
              {segments.length > visibleSegments.length + additionalSegments.length && <p className="objective4-result-note">Showing the first 100 of {segments.length} segments.</p>}
            </details>}
          </> : <BranchUnavailable branch={audio}/>}
        </section>

        <section className="objective4-branch objective4-fusion" aria-labelledby="objective4-fusion-heading">
          <div className="objective4-branch-heading">
            <span className="objective4-branch-icon"><Layers3 size={17}/></span>
            <div><h4 id="objective4-fusion-heading">Late-fusion model</h4><p>Combined visual and audio output</p></div>
            <BranchStatus status={fusion.status}/>
          </div>
          {fusion.status === 'unvalidated'
            ? <>
              <p className="objective4-fusion-warning">This model's output-label mapping and training are unvalidated. Its scores are not maintenance findings.</p>
              <div className="objective4-fusion-meta">
                <span><b>{formatCount(asFiniteNumber(fusion.output_count))}</b><small>Unlabelled outputs</small></span>
                <span><b>{formatCount(pairedSamples)}</b><small>Paired samples</small></span>
              </div>
              {fusionScores.length > 0 && <details className="objective4-result-details">
                <summary>View raw, unlabelled fusion scores</summary>
                <div className="objective4-fusion-scores">
                  {fusionScores.map((score, index) => <span key={index}>Output {String(index + 1).padStart(2, '0')}<b>{formatDecimal(asFiniteNumber(score))}</b></span>)}
                </div>
              </details>}
            </>
            : <BranchUnavailable branch={fusion}/>}
        </section>
      </div>

      <details className="objective4-result-details objective4-run-details">
        <summary>Processing details</summary>
        <div className="objective4-run-meta">
          {result.job_id && <span><small>Analysis ID</small><b>{result.job_id}</b></span>}
          {asFiniteNumber(image.frame_interval_seconds) !== null && <span><small>Visual sampling interval</small><b>Every {formatDecimal(asFiniteNumber(image.frame_interval_seconds))} sec</b></span>}
          {asFiniteNumber(audio.window_seconds) !== null && <span><small>Audio window</small><b>{formatDecimal(asFiniteNumber(audio.window_seconds))} sec</b></span>}
          {asFiniteNumber(audio.hop_seconds) !== null && <span><small>Audio step</small><b>{formatDecimal(asFiniteNumber(audio.hop_seconds))} sec</b></span>}
        </div>
      </details>
      <p className="objective4-results-disclaimer">{result.disclaimer || 'Model-generated observations require review by qualified maintenance personnel and do not replace approved maintenance procedures.'}</p>
    </div>
  </Card>;
}

function ResultMetric({ label, value, detail }) {
  return <div className="objective4-result-metric"><small>{label}</small><b>{value}</b><span>{detail}</span></div>;
}

function BranchStatus({ status }) {
  const label = status === 'available' ? 'Available' : status === 'unvalidated' ? 'Unvalidated' : status === 'failed' ? 'Failed' : 'Unavailable';
  return <span className={`objective4-branch-status ${status === 'available' ? 'available' : status === 'failed' ? 'failed' : 'muted'}`}>{label}</span>;
}

function BranchUnavailable({ branch }) {
  const detail = [branch.error, branch.reason].find(value => typeof value === 'string' && value.trim());
  return <div className={`objective4-empty-result${branch.status === 'failed' ? ' failed' : ''}`}>
    {detail || (branch.status === 'failed' ? 'This analysis branch failed.' : 'This analysis branch did not return results.')}
  </div>;
}

function AudioSegment({ segment }) {
  const anomalyLabel = segment.anomaly_detected === true
    ? 'Above research threshold'
    : segment.anomaly_detected === false
      ? 'Within threshold'
      : 'Not assessed';
  const reconstructionError = asFiniteNumber(segment.reconstruction_error);
  const threshold = asFiniteNumber(segment.class_threshold);

  return <article className="objective4-audio-segment">
    <div className="objective4-segment-engine">
      <time>{formatTime(segment.start_sec)}–{formatTime(segment.end_sec)}</time>
      <b>{formatLabel(segment.engine_type)}</b>
      <small>Class confidence · {formatPercent(asFiniteNumber(segment.engine_confidence))}</small>
    </div>
    <div className="objective4-segment-anomaly">
      <span className={`objective4-anomaly-status ${segment.anomaly_detected === true ? 'attention' : ''}`}>{anomalyLabel}</span>
      {reconstructionError !== null && threshold !== null && <small>Score {formatDecimal(reconstructionError)} · threshold {formatDecimal(threshold)}</small>}
    </div>
  </article>;
}

function formatFileSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function asRecord(value) {
  return value && typeof value === 'object' && !Array.isArray(value) ? value : {};
}

function asRecords(value) {
  return Array.isArray(value) ? value.filter(item => item && typeof item === 'object' && !Array.isArray(item)) : [];
}

function asFiniteNumber(value) {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function formatCount(value) {
  return value === null ? '—' : Math.max(0, Math.floor(value)).toLocaleString();
}

function formatDecimal(value) {
  return value === null ? 'Not returned' : value.toFixed(3);
}

function formatPercent(value) {
  return value === null ? 'Not returned' : `${(value * 100).toFixed(1)}%`;
}

function confidenceWidth(value) {
  return value === null ? 0 : Math.max(0, Math.min(100, value * 100));
}

function formatTime(value) {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) return 'Time unavailable';
  const totalSeconds = Math.floor(value);
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const seconds = totalSeconds % 60;
  return hours > 0
    ? `${hours}:${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}`
    : `${minutes}:${String(seconds).padStart(2, '0')}`;
}

function formatLabel(value) {
  if (typeof value !== 'string' || value.length === 0) return 'Label unavailable';
  if (value === 'no_engine_detected') return 'No engine detected';
  if (value === 'no_defect') return 'No defect';
  return value.replaceAll('_', ' ').replace(/\b\w/g, character => character.toUpperCase());
}
