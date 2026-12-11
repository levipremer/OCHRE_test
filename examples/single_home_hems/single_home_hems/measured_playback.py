"""Approved November 2026 meter preparation; source export remains untouched."""
from pathlib import Path
import json
import pandas as pd
import numpy as np

TZ = 'America/Indiana/Indianapolis'
NAMES = ('EV_charger', 'Home_Hub_total', 'total_home_demand_hh')
START = pd.Timestamp('2026-11-28', tz=TZ)
SCORE_START = pd.Timestamp('2026-11-29', tz=TZ)
SCORE_END = pd.Timestamp('2026-12-06', tz=TZ)
END = pd.Timestamp('2026-12-07', tz=TZ)


def prepare_measured_playback(path):
    data = pd.read_csv(path)
    if set(data.measurement) != set(NAMES) or set(data.field) != {'value'}:
        raise ValueError('Expected only the three approved meters and value field')
    data['time'] = pd.to_datetime(data.timestamp_utc, utc=True).dt.tz_convert(TZ)
    index = pd.date_range(START, END, freq='min', inclusive='left')
    meters, quality = {}, {}
    for name in NAMES:
        source = data.loc[data.measurement == name].copy()
        if source.time.duplicated().any() or source.tags_json.nunique() != 1:
            raise ValueError(f'Ambiguous meter series: {name}')
        series = source.set_index('time').value.astype(float).sort_index()
        if name != 'total_home_demand_hh':
            series.index += pd.Timedelta(minutes=1)
        # Include endpoints outside the requested slice when interpolating.
        full = series.reindex(pd.date_range(series.index.min(), series.index.max(), freq='min'))
        missing = full.isna()
        lengths = missing.groupby((~missing).cumsum()).transform('sum')
        filled = full.interpolate(method='time', limit_area='inside')
        allowed = missing & lengths.le(12) & filled.notna()
        flags = pd.Series('observed', index=full.index)
        flags.loc[missing] = 'unresolved'
        full.loc[allowed] = filled.loc[allowed]
        flags.loc[allowed] = 'linear_interpolation'
        if name == 'EV_charger':
            gap = pd.date_range(pd.Timestamp('2026-12-04 06:06', tz=TZ), periods=41, freq='min')
            if full.reindex(gap).isna().all() and full.get(gap[0]-pd.Timedelta('1min')) == 0 and full.get(gap[-1]+pd.Timedelta('1min')) == 0:
                full.loc[gap] = 0.
                flags.loc[gap] = 'approved_zero_fill_41min'
        meters[name] = full.reindex(index)
        quality[name] = flags.reindex(index).fillna('unresolved')
    meters = pd.DataFrame(meters)
    quality = pd.DataFrame(quality)
    if not np.isfinite(meters.to_numpy()).all():
        raise ValueError('Unresolved meter gaps remain in replay window')
    truth = pd.DataFrame({
        'eligible_load_kw': (meters.Home_Hub_total-meters.EV_charger)/1000,
        'hub_non_ev_kw': (meters.Home_Hub_total-meters.EV_charger)/1000,
        'outside_hub_with_resistance_kw': (meters.total_home_demand_hh-meters.Home_Hub_total)/1000,
    }, index=index)
    truth.index.name = 'timestamp'
    # Approved exception: unequal meter gaps straddle a charging shutdown.
    # Interpolate the non-EV residual between jointly observed endpoints.
    left = pd.Timestamp('2026-12-02 01:00', tz=TZ)
    right = pd.Timestamp('2026-12-02 01:07', tz=TZ)
    residual = truth.loc[left:right, 'eligible_load_kw'].copy()
    if not quality.loc[[left, right], ['Home_Hub_total', 'EV_charger']].eq('observed').all().all():
        raise ValueError('Approved residual-gap endpoints are no longer observed')
    residual.iloc[1:-1] = np.nan
    residual = residual.interpolate(method='time')
    truth.loc[left:right, ['eligible_load_kw', 'hub_non_ev_kw']] = np.column_stack([residual, residual])
    quality['derived_hub'] = 'meter_difference'
    quality.loc[residual.index[1:-1], 'derived_hub'] = 'approved_joint_endpoint_interpolation'
    negative = truth.lt(0)
    if negative.any().any():
        bad = truth.loc[negative.any(axis=1)]
        raise ValueError(f'Negative derived loads after approved preparation: {len(bad)} minutes; first rows:\n{bad.head().to_string()}')
    return truth, quality, meters


def remaining_horizon(timestamp, nominal, end=END):
    """Shorten at the data boundary; never repeat, pad, or extrapolate truth."""
    value = min(pd.Timedelta(nominal), end - pd.Timestamp(timestamp))
    if value <= pd.Timedelta(0) or value % pd.Timedelta(minutes=15):
        raise ValueError('Solve horizon must contain positive complete 15-minute intervals')
    return value


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('export', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    truth, quality, meters = prepare_measured_playback(args.export)
    args.output.mkdir(parents=True, exist_ok=False)
    truth.to_csv(args.output/'truth.csv')
    quality.to_csv(args.output/'quality.csv', index_label='timestamp')
    meters.to_csv(args.output/'aligned_meters_w.csv', index_label='timestamp')
    metadata = dict(source=str(args.export.resolve()), timezone=TZ, units='kW',
        start=str(START), score_start=str(SCORE_START), score_end=str(SCORE_END), end_exclusive=str(END),
        timestamp_shift_minutes={'EV_charger':1,'Home_Hub_total':1,'total_home_demand_hh':0},
        quality_counts={c:quality[c].value_counts().to_dict() for c in quality})
    (args.output/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(json.dumps(metadata, indent=2))

if __name__ == '__main__':
    main()
