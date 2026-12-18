import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Activity, AlertTriangle, ArrowRight, Download, FileText, Upload, X } from 'lucide-react';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { API, api, apiBlob } from '../../shared/api/client.js';
import { Card, ErrorMessage, PageIntro } from '../../shared/components/index.js';
import { createObjective1Form, validateVideoFile } from './requests.js';
import './styles/objective1.css';
import './styles/refresh.css';

function Objective1Analysis() {
  const [video, setVideo] = useState(null);
  const [eyeCsv, setEyeCsv] = useState(null);
  const [job, setJob] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [pollError, setPollError] = useState('');
  const [pollRetry, setPollRetry] = useState(0);
  const [metadata, setMetadata] = useState(null);
  const [previewError, setPreviewError] = useState('');
  const [visualization, setVisualization] = useState(null);
  const [visualizationRetry, setVisualizationRetry] = useState(0);
  const [videoUrl, setVideoUrl] = useState('');
  const videoInputRef = useRef(null);
  const videoRef = useRef(null);
  const videoUrlRef = useRef('');
  const submitController = useRef(null);
  const submitGeneration = useRef(0);
  videoUrlRef.current = videoUrl;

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
    submitGeneration.current += 1;
    submitController.current?.abort();
  }, []);

  useEffect(() => {
    if (!job?.job_id || !['queued', 'running'].includes(job.status)) return;
    let active = true;
    let timer;
    let controller;
    const poll = async () => {
      controller = new AbortController();
      try {
        const payload = await api(`/objective1/jobs/${job.job_id}`, { signal: controller.signal, timeoutMs: 20000 });
        if (!active) return;
        if (!['queued', 'running', 'completed', 'failed'].includes(payload.status)) {
          throw new Error('The server returned an unrecognized analysis status.');
        }
        const nextJob = { ...payload, job_id: job.job_id };
        if (payload.status === 'completed') {
          if (!payload.result || typeof payload.result !== 'object' || Array.isArray(payload.result)) {
            throw new Error('The analysis completed, but its results were missing or invalid.');
          }
          setJob(nextJob);
          setResult(payload.result);
          setError('');
          setPollError('');
          return;
        }
        setJob(nextJob);
        setPollError('');
        if (payload.status === 'failed') {
          setError(payload.error || 'The analysis could not be completed.');
          return;
        }
        timer = setTimeout(poll, 1500);
      } catch (requestError) {
        if (active && requestError.message !== 'The request was cancelled.') {
          setPollError(`${requestError.message} Status checks are paused.`);
        }
      }
    };
    poll();
    return () => {
      active = false;
      clearTimeout(timer);
      controller?.abort();
    };
  }, [job?.job_id, job?.status, pollRetry]);

  useEffect(() => {
    if (!job?.job_id || !result) return undefined;
    let active = true;
    let timer;
    let controller;
    const pollVisualization = async () => {
      controller = new AbortController();
      try {
        const payload = await api(`/objective1/jobs/${job.job_id}/visualization`, { signal: controller.signal, timeoutMs: 20000 });
        if (!active) return;
        if (!['queued', 'running', 'completed', 'failed'].includes(payload.status)) {
          throw new Error('The server returned an unrecognized visual review status.');
        }
        if (payload.status === 'completed' && (typeof payload.video_url !== 'string' || !Array.isArray(payload.timeline))) {
          throw new Error('The visual review completed, but its video or frame details were missing.');
        }
        setVisualization(payload);
        if (['queued', 'running'].includes(payload.status)) {
          timer = setTimeout(pollVisualization, 1500);
        }
      } catch (requestError) {
        if (active && requestError.message !== 'The request was cancelled.') {
          setVisualization({
            status: 'error',
            error: requestError.message,
          });
        }
      }
    };
    pollVisualization();
    return () => {
      active = false;
      clearTimeout(timer);
      controller?.abort();
    };
  }, [job?.job_id, result, visualizationRetry]);

  function resetAnalysis() {
    submitGeneration.current += 1;
    submitController.current?.abort();
    submitController.current = null;
    setSubmitting(false);
    setVideoUrl('');
    setJob(null);
    setResult(null);
    setError('');
    setPollError('');
    setMetadata(null);
    setPreviewError('');
    setVisualization(null);
    setVisualizationRetry(0);
  }

  function selectVideo(file) {
    resetAnalysis();
    const validationMessage = validateVideoFile(file);
    if (validationMessage) {
      setVideo(null);
      setEyeCsv(null);
      setError(validationMessage);
      if (videoInputRef.current) videoInputRef.current.value = '';
      return;
    }
    setVideo(file);
    setEyeCsv(null);
  }

  function recordVideoMetadata(event) {
    const player = event.currentTarget;
    if (player.currentSrc !== videoUrlRef.current) return;
    setMetadata({
      duration: Number.isFinite(player.duration) ? player.duration : null,
      width: player.videoWidth,
      height: player.videoHeight,
    });
    setPreviewError('');
  }

  function reportPreviewError(event, message) {
    if (event.currentTarget.currentSrc === videoUrlRef.current) setPreviewError(message);
  }

  async function submitAnalysis() {
    if (!video || submitting || ['queued', 'running'].includes(job?.status)) return;
    const generation = ++submitGeneration.current;
    submitController.current?.abort();
    const controller = new AbortController();
    submitController.current = controller;
    setSubmitting(true); setError(''); setPollError(''); setResult(null); setJob(null); setVisualization(null);
    const form = createObjective1Form(video, eyeCsv);
    const uploadTimeoutMs = Math.max(45_000, Math.ceil(video.size / (512 * 1024)) * 1000 + 30_000);
    try {
      const payload = await api('/objective1/analyze', { method: 'POST', body: form, signal: controller.signal, timeoutMs: uploadTimeoutMs });
      if (generation !== submitGeneration.current) return;
      if (typeof payload.job_id !== 'string' || !payload.job_id) {
        throw new Error('The server did not return an analysis job identifier.');
      }
      if (!['queued', 'running', 'completed', 'failed'].includes(payload.status)) {
        throw new Error('The server returned an unrecognized analysis status.');
      }
      setJob(payload);
      if (payload.status === 'completed') {
        if (!payload.result || typeof payload.result !== 'object' || Array.isArray(payload.result)) {
          throw new Error('The analysis completed, but its results were missing or invalid.');
        }
        setResult(payload.result);
      } else if (payload.status === 'failed') {
        setError(payload.error || 'The analysis could not be completed.');
      }
    } catch (requestError) {
      if (generation === submitGeneration.current && requestError.name !== 'AbortError') {
        setError(requestError.message);
      }
    } finally {
      if (generation === submitGeneration.current) {
        setSubmitting(false);
        submitController.current = null;
      }
    }
  }

  function retryStatusCheck() {
    setPollError('');
    setPollRetry(value => value + 1);
  }

  async function downloadReport() {
    if (!job?.job_id) return;
    try {
      const blob = await apiBlob(`/objective1/jobs/${job.job_id}/report`);
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = `AERO_Objective1_${job.job_id}.json`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 0);
    } catch (requestError) {
      setError(requestError.message || 'The analysis report could not be downloaded.');
    }
  }

  const activeJob = ['queued', 'running'].includes(job?.status);
  const progress = String(job?.progress || '');
  const progressLower = progress.toLowerCase();
  const audioDone = job?.status === 'completed' || /audio branch complete|video branch complete|eye behavioral branch complete|complete/.test(progressLower);
  const videoDone = job?.status === 'completed' || /video branch complete|eye behavioral branch complete|complete/.test(progressLower);
  const videoMetaText = [
    isFiniteNumberValue(metadata?.duration) ? formatMediaTime(metadata.duration) : null,
    metadata?.width && metadata?.height ? `${metadata.width} × ${metadata.height}` : null,
    video ? formatFileSize(video.size) : null,
  ].filter(Boolean).join(' · ');
  const analysisSteps = [
    { label: 'Upload received', state: job ? 'complete' : 'pending' },
    { label: 'Analysis started', state: job?.status === 'queued' ? 'pending' : job ? 'complete' : 'pending' },
    { label: 'Audio review', state: audioDone ? 'complete' : job?.status === 'running' ? 'current' : 'pending' },
    { label: 'Video review', state: videoDone ? 'complete' : audioDone && job?.status === 'running' ? 'current' : 'pending' },
    { label: 'Result preparation', state: job?.status === 'completed' ? 'complete' : videoDone && job?.status === 'running' ? 'current' : 'pending' },
  ];

  return <>
    <PageIntro eyebrow="PILOT RESEARCH · OBJECTIVE 1" title="Pilot State & Behavioral Analysis" description="Review recorded flight-crew media and examine estimated emotional and behavioral indicators over time."/>
    <div className="objective1-research-note"><AlertTriangle size={16}/><p>These are experimental research estimates from recorded media. They are not ground-truth emotional states, pilot diagnoses, or validated measurements of stress, fatigue, attention, or fitness for duty.</p></div>
    <Card title="Recorded video" icon={Upload}>
      <div className={`objective1-input-layout ${video && !result ? 'has-preview' : ''}`}>
        <div className="objective1-file-controls">
          <label className="objective1-upload" htmlFor="objective1-video"><span>Choose a recorded video</span><input id="objective1-video" ref={videoInputRef} type="file" accept=".mp4,.mov,.mkv,.avi,.m4v,video/*" onChange={event => { const file = event.target.files?.[0]; if (file) selectVideo(file); }}/><small>MP4, MOV, MKV, AVI, or M4V · up to 250 MB</small></label>
          {video && <div className="objective1-file-meta"><b title={video.name}>{video.name}</b><span>{videoMetaText || 'Reading video details…'}</span><button className="button-outline" type="button" onClick={() => { selectVideo(null); if (videoInputRef.current) videoInputRef.current.value = ''; }}>Remove video</button></div>}
          <details className="objective1-advanced">
            <summary>Advanced behavioral data (optional)</summary>
            <p>Optional facial movement tracking data, if already available. Video analysis can run without it.</p>
            <label className="objective1-upload" htmlFor="objective1-tracking"><span>Facial movement tracking data</span><input id="objective1-tracking" type="file" accept=".csv,text/csv" onChange={event => setEyeCsv(event.target.files?.[0] || null)}/><small>{eyeCsv ? eyeCsv.name : 'Compatible CSV file · optional'}</small></label>
            {eyeCsv && <button className="button-outline objective1-remove-tracking" type="button" onClick={() => setEyeCsv(null)}>Remove tracking file</button>}
          </details>
          {error && !job && <ErrorMessage text={error}/>}
          <div className="objective1-submit"><p>Independent review is required. Results do not establish accident findings or pilot diagnoses.</p><button className="button-primary" disabled={!video || submitting || (activeJob && !pollError)} onClick={pollError ? retryStatusCheck : submitAnalysis}>{pollError ? 'Retry status check' : submitting ? 'Uploading video…' : activeJob ? 'Analysis in progress' : job?.status === 'failed' ? 'Run analysis again' : 'Start analysis'} <ArrowRight size={15}/></button></div>
        </div>
        {video && !result && <div className="objective1-preview">
          <div className="objective1-preview-heading"><b>Video preview</b><span>Review before analysis</span></div>
          {videoUrl && <video key={videoUrl} ref={videoRef} src={videoUrl} controls playsInline preload="metadata" onLoadedMetadata={recordVideoMetadata} onError={event => reportPreviewError(event, 'This browser could not preview the selected video. You can still submit it for analysis.')}>Video preview is not supported by this browser.</video>}
          {previewError && <p className="objective1-inline-warning">{previewError}</p>}
        </div>}
      </div>
    </Card>
    {job && <Card title="Analysis progress" icon={Activity} className="objective1-progress-card">
      <div className="objective1-progress-summary" aria-live="polite"><span className={`objective1-status ${job.status}`}>{pollError ? 'Status check paused' : job.status === 'completed' ? 'Completed' : job.status === 'failed' ? 'Failed' : job.status === 'queued' ? 'Queued' : 'In progress'}</span><span>{pollError ? 'The analysis job is still recorded, but status updates need to be retried.' : progress || 'Waiting for an update from the analysis service.'}</span></div>
      <ol className="objective1-progress-steps">{analysisSteps.map(step => <li className={`step-${step.state}`} key={step.label}><span>{step.state === 'complete' ? '✓' : step.state === 'current' ? '•' : '—'}</span><b>{step.label}</b></li>)}</ol>
      {pollError && <div className="objective1-poll-retry"><ErrorMessage text={pollError}/><button className="button-outline" onClick={retryStatusCheck}>Retry status check</button></div>}
      {job.status === 'failed' && <p className="objective1-inline-warning">{job.error || error || 'The analysis could not be completed.'}</p>}
    </Card>}
    {result && <>
      <Objective1Results result={result} video={video} videoUrl={videoUrl} videoRef={videoRef} onMetadata={recordVideoMetadata} onPreviewError={reportPreviewError} metadata={metadata} previewError={previewError} visualization={visualization} jobId={job?.job_id} onRetryVisualization={() => { setVisualization(null); setVisualizationRetry(value => value + 1); }} onReport={downloadReport}/>
      {error && <ErrorMessage text={error}/>}
    </>}
  </>;
}

export function VisualVideoReview({ video, videoUrl, videoRef, metadata, onMetadata, onPreviewError, previewError, visualization, jobId, onRetry, onSeek }) {
  const [annotatedError, setAnnotatedError] = useState('');
  const timeline = Array.isArray(visualization?.timeline) ? visualization.timeline : [];
  const annotatedUrl = visualization?.video_url
    ? new URL(visualization.video_url, API).toString()
    : `${API}/objective1/jobs/${jobId}/visualization/video`;

  useEffect(() => {
    setAnnotatedError('');
  }, [jobId]);

  return <Card title="Visual Video Review" icon={Activity} className="objective1-visual-review">
    <p className="objective1-section-note">A separate diagnostic frame review. It does not replace the primary video estimates or audio/video fusion. Predictions are experimental, not ground-truth emotions or validated assessments of a pilot’s condition.</p>
    <div className="objective1-visual-grid">
      <div className="objective1-visual-player">
        <h3>Original uploaded video</h3>
        <div className="objective1-video-name" title={video?.name || ''}>{video?.name || 'File name unavailable'}</div>
        {videoUrl && <video ref={videoRef} src={videoUrl} controls playsInline preload="metadata" onLoadedMetadata={onMetadata} onError={event => onPreviewError(event, 'This browser could not preview the selected video.')}>Video preview is not supported by this browser.</video>}
        {previewError && <p className="objective1-inline-warning">{previewError}</p>}
        <small>{metadata?.width && metadata?.height ? `${metadata.width} × ${metadata.height}` : 'Original recording with playback controls'}</small>
      </div>
      <div className="objective1-visual-player">
        <h3>Annotated diagnostic video</h3>
        {visualization?.status === 'completed' && !annotatedError && <video key={jobId} src={annotatedUrl} controls playsInline preload="metadata" onError={() => setAnnotatedError('The annotated video was generated, but this browser could not play it.')}>Video playback is not supported by this browser.</video>}
        {['queued', 'running'].includes(visualization?.status) && <div className="objective1-visual-state" role="status"><span className="objective1-status">{visualization.progress || 'Preparing the annotated video…'}</span><p>The visual review runs separately after the existing analysis results are ready.</p></div>}
        {!visualization && <div className="objective1-visual-state" role="status"><p>Waiting for the visual review status…</p></div>}
        {(visualization?.status === 'failed' || visualization?.status === 'error' || annotatedError) && <div className="objective1-visual-error" role="alert"><p>{annotatedError || visualization?.error || 'The diagnostic video could not be generated.'}</p>{visualization?.status === 'error' && <button className="button-outline" type="button" onClick={onRetry}>Retry visual review status</button>}</div>}
        {visualization?.status === 'completed' && <small>{visualization.frames_processed} frames reviewed · {visualization.fps?.toFixed?.(2) || '—'} fps</small>}
      </div>
    </div>
    {visualization?.status === 'completed' && <p className="objective1-section-note">{visualization.source_audio_present ? 'The original audio track was preserved in the annotated MP4.' : 'No audio track was detected in the uploaded video.'} Frames without a detected face contain no emotion prediction.</p>}
    {visualization?.status === 'completed' && timeline.length > 0 && <>
      <h3 className="objective1-visual-timeline-title">Frame-level predictions</h3>
      <TimelineRows rows={timeline.slice(0, 8)} type="visualization" onSeek={onSeek}/>
      {timeline.length > 8 && <details className="objective1-visual-all-frames"><summary>Show all {timeline.length} detected-face frames</summary><TimelineRows rows={timeline.slice(8)} type="visualization" onSeek={onSeek}/></details>}
    </>}
    {visualization?.status === 'completed' && timeline.length === 0 && <div className="inline-empty">No face was detected. The annotated video contains no emotion labels for these frames.</div>}
  </Card>;
}

function Objective1Results({ result, video, videoUrl, videoRef, metadata, onMetadata, onPreviewError, previewError, visualization, jobId, onRetryVisualization, onReport }) {
  const audio = result.audio || {};
  const videoResult = result.video || {};
  const behavior = result.eye_tracking || {};
  const fusion = result.fusion;
  const seekTo = seconds => {
    if (videoRef.current && isFiniteNumberValue(seconds)) {
      videoRef.current.currentTime = Math.max(0, Number(seconds));
      videoRef.current.play().catch(() => {});
    }
  };
  const videoTimeline = Array.isArray(videoResult.timeline) ? videoResult.timeline : [];
  const disagreement = Array.isArray(fusion?.timeline) ? fusion.timeline.filter(row => row.branches_agree === false) : [];
  const fusedProbabilities = averageProbabilities(
    Array.isArray(fusion?.timeline) ? fusion.timeline.map(row => row.fused_probabilities) : [],
  );
  const statusLabel = status => status === 'available' ? 'Available' : status === 'unavailable' ? 'Not provided' : status === 'failed' ? 'Not completed' : 'Not returned';

  return <section className="objective1-results">
    <div className="objective1-results-heading"><div><div className="eyebrow">ANALYSIS RESULTS</div><h2>Recording review</h2><p>Estimates and synchronized observations returned for this recording.</p></div><button className="button-outline" onClick={onReport}><Download size={14}/> Download report</button></div>
    <div className="objective1-results-top">
      <Card title="Analysis overview" icon={Activity}>
        <div className="objective1-overview-cards">
          <Objective1Summary label="Overall status" value="Completed" state="available"/>
          <Objective1Summary label="Audio analysis" value={statusLabel(audio.status)} state={audio.status}/>
          <Objective1Summary label="Video analysis" value={statusLabel(videoResult.status)} state={videoResult.status}/>
          <Objective1Summary label="Behavioral tracking" value={statusLabel(behavior.status)} state={behavior.status}/>
        </div>
        <details className="objective1-details"><summary>Recording and processing details</summary><div className="objective1-record-details"><span><small>VIDEO</small><b title={video?.name || ''}>{video?.name || 'File name unavailable'}</b></span><span><small>DURATION</small><b>{isFiniteNumberValue(metadata?.duration) ? formatMediaTime(metadata.duration) : 'Not returned'}</b></span><span><small>ANALYZED FRAMES</small><b>{Number.isFinite(videoResult.frame_count) ? videoResult.frame_count : 'Not returned'}</b></span><span><small>FRAME RATE</small><b>{Number.isFinite(videoResult.fps) ? `${videoResult.fps.toFixed(2)} fps` : 'Not returned'}</b></span></div></details>
      </Card>
    </div>

    <VisualVideoReview video={video} videoUrl={videoUrl} videoRef={videoRef} metadata={metadata} onMetadata={onMetadata} onPreviewError={onPreviewError} previewError={previewError} visualization={visualization} jobId={jobId} onRetry={onRetryVisualization} onSeek={seekTo}/>

    <div className="objective1-dashboard-grid">
      <Card title="Audio emotion estimates" icon={Activity}>
        {audio.error && <p className="objective1-inline-warning">{audio.error}</p>}
        {audio.status === 'available' && <>
          <Objective1Dominant probabilities={audio.probabilities}/>
          <ProbabilityChart probabilities={audio.probabilities} label="Audio emotion probability"/>
          <p className="objective1-section-note">{Number.isFinite(audio.segment_count) ? `${audio.segment_count} audio segments returned.` : 'Probabilities are summarized from the returned audio segments.'}</p>
        </>}
        {audio.status !== 'available' && <div className="inline-empty">Audio estimates were not returned for this recording.</div>}
      </Card>
      <Card title="Video emotion estimates" icon={Activity}>
        {videoResult.error && <p className="objective1-inline-warning">{videoResult.error}</p>}
        {videoResult.status === 'available' && <>
          <Objective1Dominant probabilities={videoResult.probabilities}/>
          <ProbabilityChart probabilities={videoResult.probabilities} label="Video emotion probability"/>
          <p className="objective1-section-note">{Number.isFinite(videoResult.frame_count) ? `${videoResult.frame_count} analyzed frames` : `${videoTimeline.length} frame timestamps returned`}{Number.isFinite(videoResult.fps) ? ` · ${videoResult.fps.toFixed(2)} frames per second` : ''}.</p>
        </>}
        {videoResult.status !== 'available' && <div className="inline-empty">Video estimates were not returned for this recording.</div>}
      </Card>
    </div>

    <Card title="Combined audio and video estimates" icon={Activity}>
      {fusion?.status === 'available' && Array.isArray(fusion.timeline) && fusion.timeline.length > 0 ? <>
        <Objective1Dominant probabilities={fusedProbabilities} label="Leading combined estimate"/>
        <ProbabilityChart probabilities={fusedProbabilities} label="Combined emotion probability"/>
        <p className="objective1-section-note">Distribution averaged across {fusion.timeline.length} synchronized audio/video segments. A disagreement means the sources returned different estimates; it does not establish which estimate is correct.</p>
        {disagreement.length > 0 && <div className="objective1-disagreement"><b>{disagreement.length} segments with different audio and video estimates</b><div>{disagreement.map((row, index) => <button key={`${row.start_sec}-${index}`} onClick={() => seekTo(row.start_sec)}><span>{formatMediaTime(row.start_sec)}–{formatMediaTime(row.end_sec)}</span><b>Audio: {row.audio_emotion} · Video: {row.video_emotion}</b></button>)}</div></div>}
        <TimelineRows rows={fusion.timeline} type="fusion" onSeek={seekTo}/>
      </> : <div className="inline-empty">Combined estimates are unavailable because the service did not return synchronized audio and video results.</div>}
    </Card>

    <Card title="Behavioral tracking" icon={Activity}>
      {behavior.status === 'available' && Array.isArray(behavior.timeline) && behavior.timeline.length > 0 ? <>
        <p className="objective1-section-note">Timestamped measurements returned from the supplied tracking data.</p>
        <TimelineRows rows={behavior.timeline} type="behavior" onSeek={seekTo}/>
      </>       : behavior.status === 'unavailable' ? <div className="inline-empty">{behaviorUnavailableNote(audio.status, videoResult.status)}</div>
        : behavior.status === 'failed' ? <div className="inline-empty">{behavior.error || 'Behavioral tracking could not be completed.'}</div>
          : behavior.status === 'available' ? <div className="inline-empty">Tracking data was processed, but no timestamped behavioral measures were returned.</div>
            : <div className="inline-empty">No behavioral tracking result was returned.</div>}
    </Card>
    <div className="objective1-disclaimer"><AlertTriangle size={16}/><p>These results represent experimental research estimates derived from recorded media. They are not ground-truth emotional states, pilot diagnoses, or validated measurements of stress, fatigue, attention, or fitness for duty.</p></div>
  </section>;
}

function Objective1Summary({ label, value, state }) {
  const statusClass = state === 'available' ? 'available' : state === 'failed' ? 'failed' : state === 'unavailable' ? 'unavailable' : '';
  return <div className="objective1-summary-item"><small>{label}</small><b className={statusClass}>{value}</b></div>;
}

function Objective1Dominant({ probabilities, label = 'Dominant estimated emotion' }) {
  const entries = probabilityEntries(probabilities);
  if (!entries.length) return <p className="objective1-inline-warning">No probability distribution was returned.</p>;
  const [emotion, probability] = entries.reduce((best, item) => item[1] > best[1] ? item : best);
  return <div className="objective1-dominant"><span>{label}</span><b>{emotion}</b><strong>{(probability * 100).toFixed(1)}%</strong></div>;
}

function ProbabilityChart({ probabilities, label }) {
  const entries = probabilityEntries(probabilities);
  if (!entries.length) return <div className="inline-empty">No probability distribution was returned.</div>;
  const chartData = entries.map(([name, value]) => ({ name: name[0].toUpperCase() + name.slice(1), value }));
  return <div className="objective1-chart" role="img" aria-label={label}>
    <ResponsiveContainer width="100%" height={Math.max(230, chartData.length * 30)}>
      <BarChart data={chartData} layout="vertical" margin={{ top: 5, right: 24, left: 4, bottom: 5 }}>
        <CartesianGrid stroke="#e8edf1" horizontal={false}/>
        <XAxis type="number" domain={[0, 1]} tickFormatter={value => `${Math.round(value * 100)}%`} axisLine={false} tickLine={false}/>
        <YAxis type="category" dataKey="name" width={76} axisLine={false} tickLine={false}/>
        <Tooltip formatter={value => `${(Number(value) * 100).toFixed(1)}%`}/>
        <Bar dataKey="value" fill="#397b9f" radius={[0, 3, 3, 0]} barSize={15}/>
      </BarChart>
    </ResponsiveContainer>
  </div>;
}

function TimelineRows({ rows, type, onSeek }) {
  if (!Array.isArray(rows) || !rows.length) return <div className="inline-empty">No timeline data was returned.</div>;
  return <div className="objective1-timeline">
    {rows.map((row, index) => {
      const start = type === 'video' || type === 'visualization' ? row.timestamp_sec : row.start_sec ?? row.time_sec;
      const end = row.end_sec;
      const emotion = type === 'fusion' ? row.fused_emotion : row.predicted_emotion;
      const time = isFiniteNumberValue(start)
        ? `${formatMediaTime(start)}${isFiniteNumberValue(end) ? `–${formatMediaTime(end)}` : ''}`
        : 'Time unavailable';
      const detail = type === 'fusion'
        ? `Audio: ${row.audio_emotion || 'Not returned'} · Video: ${row.video_emotion || 'Not returned'} · ${row.branches_agree === true ? 'estimates agree' : row.branches_agree === false ? 'estimates differ' : 'agreement not returned'}`
        : type === 'visualization'
          ? `Predicted probability: ${isFiniteNumberValue(row.confidence) ? `${(Number(row.confidence) * 100).toFixed(1)}%` : 'Not returned'}`
        : type === 'behavior'
          ? ['gaze_angle_x', 'gaze_angle_y', 'pose_Tx', 'pose_Ty', 'pose_Tz', 'confidence'].filter(key => row[key] !== null && row[key] !== undefined).map(key => `${key.replaceAll('_', ' ')}: ${formatMeasurement(row[key])}`).join(' · ') || 'Timestamped tracking record'
          : null;
      return <div className="objective1-timeline-row" key={`${time}-${index}`}>
        <button type="button" className={type === 'video' || type === 'visualization' || type === 'fusion' || type === 'audio' ? 'objective1-time-button' : 'objective1-time-button static'} onClick={() => { if (type !== 'behavior') onSeek(start); }} disabled={type === 'behavior' || !isFiniteNumberValue(start)}>{time}</button>
        <b>{emotion ? String(emotion).replaceAll('_', ' ') : type === 'behavior' ? 'Behavioral measurements' : 'Estimate not returned'}</b>
        {detail && <small>{detail}</small>}
      </div>;
    })}
  </div>;
}

function probabilityEntries(probabilities) {
  return Object.entries(probabilities || {}).filter(([, value]) => typeof value === 'number' && Number.isFinite(value));
}

function averageProbabilities(distributions) {
  const valid = distributions.filter(item => item && typeof item === 'object');
  if (!valid.length) return null;
  const names = Object.keys(valid[0]);
  return Object.fromEntries(names.map(name => {
    const values = valid.map(item => item[name]).filter(value => typeof value === 'number' && Number.isFinite(value));
    return [name, values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null];
  }));
}

function formatMediaTime(seconds) {
  const value = Number(seconds);
  if (!isFiniteNumberValue(seconds) || value < 0) return '—';
  const total = Math.floor(value);
  const minutes = Math.floor(total / 60);
  const remaining = total % 60;
  const tenths = Math.floor((value - total) * 10);
  return `${String(minutes).padStart(2, '0')}:${String(remaining).padStart(2, '0')}.${tenths}`;
}

function isFiniteNumberValue(value) {
  return value !== null && value !== undefined && value !== '' && Number.isFinite(Number(value));
}

function formatFileSize(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return '';
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${Math.round(bytes)} B`;
}

function formatMeasurement(value) {
  if (value === null || value === undefined || value === '') return 'Not recorded';
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(3) : String(value);
}

function behaviorUnavailableNote(audioStatus, videoStatus) {
  if (audioStatus === 'available' && videoStatus === 'available') {
    return 'Behavioral tracking data was not provided. Audio and video analysis are available.';
  }
  const available = [
    audioStatus === 'available' ? 'audio analysis' : null,
    videoStatus === 'available' ? 'video analysis' : null,
  ].filter(Boolean);
  const unavailable = [
    audioStatus !== 'available' ? 'audio analysis' : null,
    videoStatus !== 'available' ? 'video analysis' : null,
  ].filter(Boolean);
  const availableText = available.length ? `${available.join(' and ')} ${available.length === 1 ? 'is' : 'are'} available` : 'audio and video analysis did not return results';
  return `Behavioral tracking data was not provided. ${availableText}${unavailable.length ? `; ${unavailable.join(' and ')} did not return results` : ''}.`;
}

export default Objective1Analysis;


