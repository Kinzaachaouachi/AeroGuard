# Objective 4 frontend module

Objective 4's frontend accepts a recorded aircraft video and submits it as multipart field `video` to `POST /objective4/analyze`. The response follows Objective 1's asynchronous job shape: `job_id` plus a `queued`, `running`, `completed`, or `failed` status; jobs are read from `GET /objective4/jobs/{job_id}` and completed responses include a `result` object. Completed results are presented as visual and audio summaries with expandable timelines and processing details. Late-fusion scores remain explicitly unvalidated and are shown only as optional, unlabelled technical values.

The page intentionally excludes Objective 1's optional advanced behavioral data section. Keep API calls in this module on `frontend/src/shared/api/client.js`, and see `docs/integration/student-module-contract.md` for module ownership guidance.
