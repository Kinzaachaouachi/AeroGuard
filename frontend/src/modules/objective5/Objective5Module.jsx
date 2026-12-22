import React, { useEffect, useState } from 'react';
import { Activity, AlertTriangle, Gauge, Image, RefreshCw, Upload } from 'lucide-react';
import { objective5Requests } from './requests.js';
import {
  createObjective5Form,
  formatProbability,
  objective5StatusLabel,
  validateObjective5Inputs,
} from './workflow.js';
import './styles/objective5.css';

export default function Objective5Module() {
  const [capability, setCapability] = useState(null);
  const [statusError, setStatusError] = useState('');
  const [image, setImage] = useState(null);
  const [sensorText, setSensorText] = useState('');
  const [sensorFileName, setSensorFileName] = useState('');
  const [validationError, setValidationError] = useState('');
  const [requestError, setRequestError] = useState('');
  const [result, setResult] = useState(null);
  const [loadingStatus, setLoadingStatus] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [imagePreview, setImagePreview] = useState(null);

  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    objective5Requests.fetchStatus({ signal: controller.signal })
      .then(value => {
        if (active) {
          setCapability(value);
          setStatusError('');
        }
      })
      .catch(error => {
        if (active && error.message !== 'The request was cancelled.') setStatusError(error.message);
      })
      .finally(() => {
        if (active) setLoadingStatus(false);
      });
    return () => {
      active = false;
      controller.abort();
    };
  }, []);

  useEffect(() => {
    if (!image) {
      setImagePreview(null);
      return undefined;
    }
    const preview = URL.createObjectURL(image);
    setImagePreview(preview);
    return () => URL.revokeObjectURL(preview);
  }, [image]);

  async function loadSensorFile(event) {
    const file = event.target.files?.[0];
    setSensorFileName(file?.name || '');
    setValidationError('');
    if (!file) return;
    if (!file.name.toLowerCase().match(/\.(csv|txt)$/)) {
      setValidationError('Choose a CSV or TXT sensor file.');
      setSensorText('');
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      setValidationError('Sensor data must be no larger than 10 MB.');
      setSensorText('');
      return;
    }
    try {
      setSensorText(await file.text());
    } catch {
      setValidationError('The selected sensor file could not be read.');
      setSensorText('');
    }
  }

  async function submit(event) {
    event.preventDefault();
    const problem = validateObjective5Inputs({ image, sensorText });
    if (problem) {
      setValidationError(problem);
      return;
    }
    setValidationError('');
    setRequestError('');
    setResult(null);
    setSubmitting(true);
    try {
      const response = await objective5Requests.analyze(
        createObjective5Form({ image, sensorText }),
      );
      setResult(response);
    } catch (error) {
      setRequestError(error.message);
    } finally {
      setSubmitting(false);
    }
  }

  return <section className="objective5">
    <header className="objective5-header">
      <div>
        <span className="objective5-kicker">RESEARCH OBJECTIVE 05</span>
        <h1>Engine Health Assistant</h1>
        <p>Review model-based anomaly indicators from engine imagery, sensor cycles, or both.</p>
      </div>
      <div className="objective5-mark" aria-hidden="true"><Gauge size={24}/></div>
    </header>

    {!capability?.ready && (
      <section className="objective5-capability" aria-live="polite">
        <div className="objective5-capability-heading">
          <span className="objective5-status-dot"/>
          <b>{loadingStatus ? 'Checking Objective 5 resources…' : 'Objective 5 is not ready'}</b>
        </div>
        {statusError && <p role="alert">{statusError}</p>}
        {!statusError && capability && (
          <div className="objective5-missing">
            <p>Install or restore the listed requirements and model files before running inference.</p>
            <ul>
              {capability.missing.map(item => <li key={item}>{item}</li>)}
            </ul>
          </div>
        )}
      </section>
    )}

    <div className="objective5-layout">
      <form className="objective5-input-card" onSubmit={submit}>
        <div className="objective5-card-heading">
          <span className="objective5-icon"><Upload size={17}/></span>
          <div><h2>New inspection</h2><p>Choose either input or combine both modalities.</p></div>
        </div>

        <div className="objective5-field">
          <span>Inspection image <small>Optional · max 20 MB</small></span>
          <label className="objective5-file-picker">
            <input
              type="file"
              aria-label="Choose inspection image"
              accept=".png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff,image/*"
              onChange={event => {
                setImage(event.target.files?.[0] || null);
                setValidationError('');
              }}
            />
            <span className="objective5-file-button">Choose file</span>
            <span className="objective5-selected-file">{image?.name || 'No file selected'}</span>
          </label>
        </div>
        {imagePreview && <img className="objective5-image-preview" src={imagePreview} alt="Selected inspection preview"/>}

        <div className="objective5-field">
          <span>Sensor CSV file <small>Optional · UTF-8 · one engine</small></span>
          <label className="objective5-file-picker">
            <input
              type="file"
              aria-label="Choose sensor CSV file"
              accept=".csv,.txt,text/csv,text/plain"
              onChange={loadSensorFile}
            />
            <span className="objective5-file-button">Choose file</span>
            <span className="objective5-selected-file">{sensorFileName || 'No file selected'}</span>
          </label>
        </div>

        <label className="objective5-field">
          <span>Or paste sensor readings <small>At least 40 valid cycles</small></span>
          <textarea
            rows={7}
            value={sensorText}
            onChange={event => {
              setSensorText(event.target.value);
              if (sensorFileName) setSensorFileName('');
              setValidationError('');
            }}
            placeholder="motor_id,time_cycle,operational_setting_1,…"
            spellCheck="false"
          />
        </label>
        <p className="objective5-hint">Sensor input needs motor_id, time_cycle, the operational_setting columns, and the 21 sensor columns.</p>
        {validationError && <p className="objective5-error" role="alert">{validationError}</p>}
        {requestError && <p className="objective5-error" role="alert">{requestError}</p>}

        <button className="objective5-submit" type="submit" disabled={!capability?.ready || submitting}>
          {submitting ? <><RefreshCw size={16} className="objective5-spin"/> Running model inference…</> : <><Activity size={16}/> Run inspection</>}
        </button>
      </form>

      <section className="objective5-results-card" aria-live="polite">
        <div className="objective5-card-heading">
          <span className="objective5-icon"><Image size={17}/></span>
          <div><h2>Inspection result</h2><p>Model output appears here after a successful analysis.</p></div>
        </div>
        {!result && <div className="objective5-empty"><AlertTriangle size={20}/><p>No result yet. Submit an image, sensor data, or both.</p></div>}
        {result && <>
          <div className={`objective5-result-status ${result.status === 'NORMAL' ? 'is-normal' : 'is-alert'}`}>
            <span>{objective5StatusLabel(result.status)}</span>
            <b>{result.status}</b>
            <p>{result.summary}</p>
          </div>
          <div className="objective5-metrics">
            <Metric label="Overall probability" value={formatProbability(result.probability)}/>
            <Metric label="Decision threshold" value={formatProbability(result.threshold)}/>
            {result.image && <Metric label="Image probability" value={formatProbability(result.image.probability)}/>}
            {result.sensor && <Metric label="Sensor probability" value={formatProbability(result.sensor.probability)}/>}
            {result.sensor && <Metric label="Estimated remaining life" value={`${result.sensor.remaining_life_cycles.toFixed(1)} cycles`}/>}
            {result.fusion && <Metric label="Image fusion weight" value={`${(result.fusion.image_weight * 100).toFixed(0)}%`}/>}
          </div>
          {result.image?.contour_png_base64 && <figure className="objective5-contour">
            <img src={`data:image/png;base64,${result.image.contour_png_base64}`} alt="Model-guided anomaly contour"/>
            <figcaption>{result.image.contour_zones} localized anomalous area(s); contour is a model-guided estimate.</figcaption>
          </figure>}
          {result.image?.contour_error && <p className="objective5-hint" role="status">Image classification completed, but contour localization was unavailable: {result.image.contour_error}</p>}
          <p className="objective5-disclaimer">{result.disclaimer}</p>
        </>}
      </section>
    </div>
  </section>;
}

function Metric({ label, value }) {
  return <div className="objective5-metric"><span>{label}</span><b>{value}</b></div>;
}
