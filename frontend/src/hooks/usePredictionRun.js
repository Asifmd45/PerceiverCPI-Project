import { useState, useRef, useEffect, useCallback } from 'react';
import { API_URL } from '../config';
import { FETCH_TIMEOUT_MS } from '../lib/constants';
import { fetchWithTimeout } from '../lib/api';

export const PIPELINE_STAGES = [
  { id: 'validate', label: 'Validate input', buttonLabel: 'Validating input…' },
  { id: 'compound', label: 'Encode compound', buttonLabel: 'Encoding compound…' },
  { id: 'protein', label: 'Encode protein', buttonLabel: 'Encoding protein…' },
  { id: 'attention', label: 'Cross-attention', buttonLabel: 'Running cross-attention…' },
  { id: 'score', label: 'Affinity readout', buttonLabel: 'Computing readout…' },
];

export function formatElapsed(ms) {
  const totalSec = Math.max(0, Math.floor(ms / 1000));
  const mins = String(Math.floor(totalSec / 60)).padStart(2, '0');
  const secs = String(totalSec % 60).padStart(2, '0');
  return `${mins}:${secs}`;
}

function prefersReducedMotion() {
  return (
    typeof window !== 'undefined' &&
    window.matchMedia &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  );
}

export function usePredictionRun() {
  const [status, setStatus] = useState('idle');
  const [activeStage, setActiveStage] = useState(-1);
  const [failedStage, setFailedStage] = useState(null);
  const [elapsedMs, setElapsedMs] = useState(0);
  const [errorMsg, setErrorMsg] = useState('');
  const [result, setResult] = useState(null);
  const [runMeta, setRunMeta] = useState(null);

  const runIdRef = useRef(0);
  const activeStageRef = useRef(-1);
  const abortRef = useRef(null);
  const timersRef = useRef(new Set());
  const intervalRef = useRef(null);

  const clearTimers = useCallback(() => {
    timersRef.current.forEach((id) => clearTimeout(id));
    timersRef.current.clear();
    if (intervalRef.current !== null) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
  }, []);

  const scheduleTimeout = useCallback((fn, delay) => {
    const id = setTimeout(() => {
      timersRef.current.delete(id);
      fn();
    }, delay);
    timersRef.current.add(id);
    return id;
  }, []);

  useEffect(() => {
    return () => {
      runIdRef.current += 1;
      clearTimers();
      if (abortRef.current) {
        abortRef.current.abort();
        abortRef.current = null;
      }
    };
  }, [clearTimers]);

  const setStageSafe = useCallback((stage) => {
    activeStageRef.current = stage;
    setActiveStage(stage);
  }, []);

  const cancelRun = useCallback(() => {
    runIdRef.current += 1;
    clearTimers();
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    setStageSafe(-1);
    setFailedStage(null);
    setElapsedMs(0);
    setErrorMsg('');
    setResult(null);
    setStatus('idle');
  }, [clearTimers, setStageSafe]);

  const clearRun = useCallback(() => {
    cancelRun();
    setRunMeta(null);
  }, [cancelRun]);

  const runPrediction = useCallback(
    async ({ dataset, version, cleanSmiles, cleanSeq, serverReady = true, onServerReady }) => {
      runIdRef.current += 1;
      const currentRunId = runIdRef.current;

      clearTimers();
      if (abortRef.current) {
        abortRef.current.abort();
      }
      const controller = new AbortController();
      abortRef.current = controller;

      const startTime = Date.now();
      setErrorMsg('');
      setResult(null);
      setFailedStage(null);
      setElapsedMs(0);
      setRunMeta({
        smilesLen: cleanSmiles.length,
        seqLen: cleanSeq.length,
        dataset,
        version,
      });

      setStageSafe(0);
      setStatus('validating');

      intervalRef.current = setInterval(() => {
        if (runIdRef.current !== currentRunId) return;
        setElapsedMs(Date.now() - startTime);
      }, 100);

      // Schedule optimistic stage progression, holding on stage 3 (Cross-attention)
      if (!serverReady) {
        scheduleTimeout(() => {
          if (runIdRef.current !== currentRunId) return;
          setStatus('waking');
          setStageSafe(1);
        }, 180);
        scheduleTimeout(() => {
          if (runIdRef.current !== currentRunId) return;
          setStatus('running');
          setStageSafe(2);
        }, 850);
        scheduleTimeout(() => {
          if (runIdRef.current !== currentRunId) return;
          setStageSafe(3);
        }, 1600);
      } else {
        scheduleTimeout(() => {
          if (runIdRef.current !== currentRunId) return;
          setStatus('running');
          setStageSafe(1);
        }, 160);
        scheduleTimeout(() => {
          if (runIdRef.current !== currentRunId) return;
          setStageSafe(2);
        }, 620);
        scheduleTimeout(() => {
          if (runIdRef.current !== currentRunId) return;
          setStageSafe(3);
        }, 1220);
      }

      try {
        const res = await fetchWithTimeout(
          `${API_URL}/predict`,
          {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              dataset,
              version,
              smiles: cleanSmiles,
              sequence: cleanSeq,
            }),
          },
          FETCH_TIMEOUT_MS,
          controller.signal
        );

        if (runIdRef.current !== currentRunId) return false;

        if (!res.ok) {
          let detail = `Server error (${res.status})`;
          try {
            const errBody = await res.json();
            if (errBody?.detail) {
              detail = typeof errBody.detail === 'string'
                ? errBody.detail
                : JSON.stringify(errBody.detail);
            }
          } catch {
            // ignore JSON parse failure on error body
          }
          throw new Error(detail);
        }

        const data = await res.json();
        if (runIdRef.current !== currentRunId) return false;

        onServerReady?.();
        clearTimers();
        setElapsedMs(Date.now() - startTime);

        const nextPayload = { prediction: data.prediction, dataset, version };
        const currentStage = Math.max(0, activeStageRef.current);

        if (prefersReducedMotion() || currentStage >= 4) {
          setStageSafe(5);
          setStatus('done');
          setResult(nextPayload);
          return true;
        }

        // Fast-forward remaining stages over ~380ms total
        const remaining = [];
        for (let s = currentStage + 1; s <= 4; s++) {
          remaining.push(s);
        }
        const stepMs = Math.max(70, Math.floor(360 / Math.max(1, remaining.length + 1)));
        remaining.forEach((stageIdx, idx) => {
          scheduleTimeout(() => {
            if (runIdRef.current !== currentRunId) return;
            setStatus('running');
            setStageSafe(stageIdx);
          }, idx * stepMs);
        });

        scheduleTimeout(() => {
          if (runIdRef.current !== currentRunId) return;
          setStageSafe(5);
          setStatus('done');
          setResult(nextPayload);
        }, remaining.length * stepMs + 60);

        return true;
      } catch (err) {
        if (runIdRef.current !== currentRunId) return false;
        if (err?.name === 'UserCancelledError') return false;

        clearTimers();
        setElapsedMs(Date.now() - startTime);
        setFailedStage(Math.max(0, activeStageRef.current));
        setStatus('error');

        if (err?.name === 'AbortError') {
          setErrorMsg('Request timed out after 90s. The server may still be waking up — please try again.');
        } else {
          setErrorMsg(err?.message || 'Prediction failed. Check your inputs and try again.');
        }
        return false;
      }
    },
    [clearTimers, scheduleTimeout, setStageSafe]
  );

  const loading = status === 'validating' || status === 'waking' || status === 'running';

  return {
    status,
    loading,
    activeStage,
    failedStage,
    elapsedMs,
    errorMsg,
    setErrorMsg,
    result,
    runMeta,
    runPrediction,
    cancelRun,
    clearRun,
  };
}
