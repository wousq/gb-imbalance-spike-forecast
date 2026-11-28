# Battery value backtest

With degradation at £10/MWh exported, forecast + fallback driven by LightGBM earns £14,078/MW/year against £14,183/MW/year for the fixed daily schedule (-0.7%), and captures 91.5% of the oracle with the same fallback (£15,383/MW/year). The same strategy driven by logistic regression earns £12,463/MW/year and by persistence (24 h max) £13,906/MW/year.

**Why.** Even perfect spike knowledge with the fallback adds only +8.5% over the fixed schedule. The oracle that discharges only on true spikes earns less than the fixed schedule (-4.1%): knowing that a half-hour is a spike is not the same as knowing it is one of the day's best hours to discharge. A 2 MWh battery at 1 MW can discharge for only about 2 hours a day, and the evening peak slots already capture most of the value, so the spike label is not aligned with this battery's decision. The θ chosen from earlier months for LightGBM + fallback stayed at 0.50, where alerts rarely fire: the strategy discharged in 2,649 half-hours against 2,676 for the fixed schedule, so it effectively reverted to it.

All strategies, degradation £10/MWh (trailing95 predictions, 22 test months):

| strategy | £/MW/year | vs fixed | % of matching oracle | cycles/year | discharges on true spikes |
|---|---|---|---|---|---|
| Fixed daily schedule | 14,183 | +0.0% | 104.3% | 321.2 | 18.6% |
| Forecast + fallback: LightGBM | 14,078 | -0.7% | 91.5% | 319.0 | 18.3% |
| Forecast + fallback: logistic regression | 12,463 | -12.1% | 81.0% | 319.7 | 18.7% |
| Forecast + fallback: persistence (24 h max) | 13,906 | -2.0% | 90.4% | 321.2 | 18.3% |
| Oracle (true spikes) + fallback | 15,383 | +8.5% | 100.0% | 307.8 | 34.5% |
| Forecast only: LightGBM | 2,152 | -84.8% | 15.8% | 65.8 | 30.7% |
| Forecast only: logistic regression | 5,000 | -64.7% | 36.8% | 190.8 | 19.0% |
| Forecast only: persistence (24 h max) | 764 | -94.6% | 5.6% | 74.7 | 15.7% |
| Oracle (true spikes), forecast only | 13,602 | -4.1% | 100.0% | 130.8 | 100.0% |

Degradation sensitivity (£/MW/year):

| strategy | £0/MWh | £10/MWh | £20/MWh |
|---|---|---|---|
| Fixed daily schedule | 20,607 | 14,183 | 7,759 |
| Forecast + fallback: LightGBM | 20,403 | 14,078 | 7,697 |
| Forecast + fallback: logistic regression | 18,856 | 12,463 | 6,069 |
| Forecast + fallback: persistence (24 h max) | 20,330 | 13,906 | 7,482 |
| Oracle (true spikes) + fallback | 21,539 | 15,383 | 9,227 |
