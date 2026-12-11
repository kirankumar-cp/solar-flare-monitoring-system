# AI-Based Solar Flare Monitoring System

This project combines a responsive dashboard, a FastAPI backend, NOAA GOES
X-ray observations, NASA DONKI event reports, and Supabase PostgreSQL storage.
Its experimental ML target is an observed GOES X-ray flux threshold crossing
within 60 minutes. It is not a forecast of event-catalog flare onset.

## Project goals

- Display current GOES 0.1–0.8 nm X-ray flux, flare class, UTC timestamp, recent
  observations, and NOAA's official probability outlook.
- Keep NASA DONKI flare reports distinct from continuous X-ray measurements.
- Store observations and reported events in Supabase without exposing database
  credentials to the browser.
- Evaluate a future-observation target using authentic NOAA observations,
  complete future windows, chronological splits, and a persistence baseline.
- Withhold ML predictions unless the model passes validation and its serving
  data is compatible with the training data.

## Architecture and technologies

| Component | Technology / responsibility |
| --- | --- |
| Frontend | HTML, CSS, JavaScript, and Chart.js; requests data from FastAPI |
| Backend | Python and FastAPI; NOAA/NASA integrations, classification, ML status |
| Database | Supabase-hosted PostgreSQL; observations, events, forecasts, logs |
| Observation source | NOAA SWPC live GOES feeds and NOAA/NCEI science-quality XRS NetCDF |
| Event source | NASA CCMC DONKI flare reports |
| ML | Scikit-learn Random Forest candidate, evaluated against persistence |

The browser never connects directly to PostgreSQL. All application timestamps
are normalized or returned in UTC. The backend's first successful database
connection initializes missing tables and indexes using `IF NOT EXISTS`; it
does not reset or drop existing tables.

## Data collection and current archive

The live NOAA history feed is short-range. The local historical archive was
downloaded from the official [NOAA/NCEI GOES XRS science-quality archive](https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/science/xrs/).
The project's downloader verifies downloaded files, leaves existing files
untouched, and can run without importing records into Supabase.

Verified local archive inventory:

| Satellite | NetCDF files | Valid one-minute rows | Valid UTC coverage | Excluded rows / gaps |
| --- | ---: | ---: | --- | --- |
| GOES-13 | 347 | 485,594 | 2015-01-13 19:54 through 2015-12-31 23:59 | 6,564 missing, 7,522 quality-flagged; 239 gaps, 93 at least one hour |
| GOES-15 | 10 | 14,337 | 2015-01-21 through 2020-01-06, sparse | 63 missing, 0 quality-flagged; 3 gaps |

Across both streams there are 488,489 distinct timestamps, including 11,442
timestamps present in both satellite streams. These streams are **not merged**
for model training. GOES-15's archive is sparse and is not included in the
training evaluation. The GOES-13 stream includes multi-hour and multi-day
outages; the longest detected gap is 5,760 missing minutes. Missing/flagged
measurements are not interpolated.

The added GOES-13 files extend the local archive through the end of 2015.
Additional same-satellite NOAA/NCEI science-quality data is not present locally
for 2016-01-01 through 2017-12-14. This is the next interval to investigate for
training improvement; verify daily file availability, quality flags, and gaps
before adding it. More historical data is not guaranteed to resolve the
evaluation failure.

### Observation quality and alignment

The training pipeline reads only the long XRS channel `xrsb_flux` in W/m²,
requires a readable `xrsb_flag`, and accepts only `xrsb_flag == 0`. Flux must be
finite and non-negative. Flag zero denotes good data; nonzero quality flags,
including bad-data, Earth-eclipse, and temperature-recovery flags, are excluded.
NetCDF timestamps are normalized to UTC, and duplicate timestamps within the
same satellite/source stream are combined. Label windows require exact
one-minute timestamps: there is no interpolation, gap filling, or
cross-satellite aggregation.

GOES-13 NCEI science-quality data is the training source. The live SWPC feed is
a different satellite/product era (currently GOES-18 in the integration
check). Cross-calibration between the training and live products has not been
verified, so the project does not use this model for live inference.

## ML target and preprocessing

The project already defines the qualifying threshold as C1.0:
`1e-6 W/m²` in the GOES 0.1–0.8 nm channel.

For each timestamp `t`:

- **Positive:** at least one transition from below C1.0 to at-or-above C1.0
  occurs in the next 60 one-minute observations.
- **Negative:** all 60 future observations are present, valid, and no upward
  crossing occurs.
- **Unknown:** any future minute is missing, interrupted, quality-flagged, or
  otherwise inadequate. Unknown rows are excluded, not treated as negatives.

Labels come from future observed GOES flux, never from the absence of an event
in NOAA or NASA catalogs. Inputs use only current and past observations.
Fourteen features summarize the current flux and past 5-, 10-, and 30-minute
windows, including log-flux means, maxima, variability, rates/trend, and
elevated-flux fractions. A feature row requires a complete 30-minute input
history, with no more than a five-minute gap between observations.

Evaluation is chronological, with 60/20/20 train/validation/test partitions
and a 60-minute embargo at split boundaries. The score threshold is selected
using validation data only, maximizing validation F1 subject to validation
false-alarm rate at most 10% and precision at least 50%. The test set is
reserved for final evaluation.
The persistence baseline predicts a crossing when current flux is already at
or above C1.0. Random Forest settings are 300 trees, maximum depth 8, minimum
leaf size 10, and balanced class weights.

## Measured dataset and model evaluation

The measured GOES-13 dataset contains **479,734 feature-history candidates**:

| Outcome | Windows |
| --- | ---: |
| Positive, known future window | 92,542 |
| Negative, known future window | 374,469 |
| Unknown/incomplete future window | 12,723 |
| Total known labeled windows | 467,011 |

After 120 labeled windows were embargoed at chronological split boundaries,
the evaluated split counts were:

| Split | Total | Positive | Negative |
| --- | ---: | ---: | ---: |
| Training | 280,146 | 57,616 | 222,530 |
| Validation | 93,342 | 17,678 | 75,664 |
| Test | 93,403 | 17,248 | 76,155 |

The validation-only score threshold was 0.59954. Random Forest performance and
the current-flux persistence baseline are:

| Split / model | Precision | Recall | F1 | False-alarm rate | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation Random Forest | 0.569 | 0.565 | 0.567 | 0.100 | 0.866 | 0.588 |
| Test Random Forest | 0.508 | 0.555 | 0.530 | 0.122 | 0.810 | 0.523 |
| Validation persistence | 0.186 | 0.232 | 0.206 | 0.237 | 0.702 | 0.255 |
| Test persistence | 0.201 | 0.249 | 0.222 | 0.224 | 0.674 | 0.241 |

Random Forest confusion matrices, in `[[true negative, false positive],
[false negative, true positive]]` order:

- Validation: `[[68104, 7560], [7696, 9982]]`
- Test: `[[66872, 9283], [7675, 9573]]`

The Random Forest improves F1 over persistence on both held-out splits, and
test precision exceeds 0.50. However, the held-out test false-alarm rate is
**12.19%**, above the required **10% maximum**. The candidate therefore failed
the model gate. No `.joblib` model artifact was retained; the offline report is
available in `models/goes_xray_threshold_metrics.json`. The reported scores
are not calibrated probabilities, and the archive evaluation is not
operational reliability certification.

**Current ML status: unavailable.** `/api/ml/prediction` reports the
C1.0/60-minute observed-flux target and offline evaluation, but it does not
issue a live prediction or invented probability. In addition to the failed
test false-alarm gate, unverified calibration between GOES-13 training data
and the live SWPC feed independently blocks live inference.

## Backend API

Start the backend as described below, then use
<http://127.0.0.1:8000/docs> for the interactive OpenAPI documentation.

| Method and route | Purpose |
| --- | --- |
| `GET /health` | API liveness and database connectivity |
| `GET /api/solar/current` | Fetch and persist the newest NOAA X-ray observation |
| `GET /api/solar/history` | Read persisted observations; supports UTC time bounds and `limit` |
| `GET /api/solar/status` | Summarize persisted observations and current activity |
| `GET /api/solar/probabilities` | Fetch NOAA's official probability outlook |
| `GET /api/solar/events` | Read persisted solar event records |
| `POST /api/solar/refresh` | Fetch and persist a fresh NOAA observation |
| `GET /api/database/status` | Report database connectivity without credentials |
| `GET /api/nasa/status` | Report sanitized NASA DONKI integration status |
| `GET /api/nasa/events` | Fetch DONKI flare reports and upsert them to PostgreSQL |
| `GET /api/ml/prediction` | Return only validated model output; currently unavailable |

**Write behavior:** `/api/solar/current`, `/api/solar/refresh`, and
`/api/nasa/events` can write/upsert data in Supabase. Other listed routes are
read/status operations. An empty DONKI response is not evidence that no flare
occurred. NOAA's official probability outlook is distinct from this project's
experimental threshold-crossing target.

Flare classes are derived from the standard GOES long-channel flux thresholds:
A (`1e-8`), B (`1e-7`), C (`1e-6`), M (`1e-5`), and X (`1e-4`) W/m². Fluxes
are reported in W/m², and timestamps are UTC.

## Database design and verified status

The backend manages these PostgreSQL tables:

- `solar_observations`: UTC observation time, satellite, flux, channel,
  source, quality metadata, and raw response; unique by time/satellite/channel.
- `solar_events`: source event identifier and times, class/peak flux, source,
  and raw event; deduplicated by key.
- `solar_forecasts`: source forecast identity, issue/target times, horizon,
  status, and raw response.
- `system_logs`: level, message, JSON context, and UTC creation time.

Indexes support observation/event chronology and source lookup. A read-only
connection check confirmed all four tables exist and sample observation/event
rows are available. No database reset or data deletion was performed. Live
service checks also fetched NOAA's current feed and 29 probability records,
and received 22 normalized NASA DONKI flare reports at the time of the check.
Those are point-in-time integration checks, not guarantees of future service
availability.

The optional `scripts.test_supabase` utility performs a uniquely tagged
insert/read/update/delete test. Run it only when authorized to create and
remove that test row. It is not part of the ordinary unit-test suite.

## Setup and execution (Windows)

From the `solar-flare-monitor` directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `SUPABASE_DB_URL` in the root `.env` to the project's PostgreSQL connection
string (not its REST API URL). Never put this value in frontend files, API
responses, logs, or source control. The CCMC DONKI API is configured by default;
`NASA_DONKI_BASE_URL` can override its base endpoint.

Start FastAPI in one PowerShell terminal:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Start the static frontend in a second terminal:

```powershell
.\.venv\Scripts\python.exe -m http.server 5500 --directory frontend
```

Open the dashboard at <http://127.0.0.1:5500> and API documentation at
<http://127.0.0.1:8000/docs>.

## Training and verification commands

Train/evaluate from the local GOES-13 archive without writing to Supabase:

```powershell
.\.venv\Scripts\python.exe -m ml.train_observed_threshold --path data\noaa_history --satellite 13
```

Run the automated test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

The following are separate live/integration checks and require network access:

```powershell
.\.venv\Scripts\python.exe -m tests.test_noaa_live
.\.venv\Scripts\python.exe -m tests.test_mongodb_noaa_live
```

The MongoDB check is read-only. The MongoDB migration utility is separate and
does not delete source records. Historical download/import commands are
available in `ml.download_noaa_history` and `ml.import_noaa_history`; historical
import writes to PostgreSQL and should only be run with explicit authorization.

## Limitations and next work

- The available GOES-13 local training period is one year and contains
  substantial gaps; GOES-15 data is sparse and kept separate.
- Collect and quality-check additional GOES-13 science-quality data, starting
  with the locally absent 2016-01-01 to 2017-12-14 interval.
- Re-evaluate only with the same held-out methodology and unchanged validation
  gates. Do not select a model based on test-set tuning.
- Validate product/satellite cross-calibration before considering live model
  inference; current GOES-18 SWPC observations are not interchangeable with
  the GOES-13 training stream without evidence.
- Improve the model only if a candidate passes all predetermined validation
  and held-out gates and outperforms persistence. Until then, keep ML
  unavailable and distinguish official NOAA outlooks, observed activity, and
  any future model output in the UI.
