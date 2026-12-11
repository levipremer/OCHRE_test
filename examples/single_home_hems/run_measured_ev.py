"""Optional measured household playback, with continuous EV control in all phases."""
from pathlib import Path
import argparse
import json
import sys
from dataclasses import asdict, replace
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
# Data-only validation must not import the package's thermal/solver stack.
sys.path.insert(0, str(Path(__file__).resolve().parent/'single_home_hems'))
from measured_playback import (
    prepare_measured_playback, remaining_horizon, START, END, SCORE_START, SCORE_END)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--measured-export', type=Path, required=True)
    parser.add_argument('--output-directory', type=Path, required=True)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--case', choices=['baseline', 'charge-heuristic', 'v2h-heuristic',
        'deterministic-milp', 'scenario-milp', 'deterministic-cvx', 'scenario-cvx',
        'oracle-milp-cuts',
        'oracle-milp', 'oracle-cvx', 'milp'], default='oracle-milp')
    parser.add_argument('--mobility-forecast-mode', choices=['scenario', 'perfect'], default='scenario')
    parser.add_argument('--smoke-minutes', type=int, default=0)
    parser.add_argument('--smoke-start', help='Local ISO time, only for a short diagnostic run')
    parser.add_argument('--ev-home-config', type=Path, default=ROOT/'examples/single_home_hems/config/unified_home.json')
    parser.add_argument('--ev-control-config', type=Path, default=ROOT/'examples/single_home_hems/config/unified_control.json')
    parser.add_argument('--mobility-vehicle', default='CA_cf0b2128878148fd')
    parser.add_argument('--mobility-source-start', default='2020-01-18 00:00:00',
                        help='Naive source-local timestamp mapped to the simulation warmup start')
    parser.add_argument('--mobility-anchor-label', default='CAL56_17, 2020-01-19 21:00')
    parser.add_argument('--mobility-history-days', type=int, default=23)
    parser.add_argument('--missing-soc-depletion-policy', choices=('error', 'inferred'), default='error')
    parser.add_argument('--battery-replacement-cost-per-kwh', type=float, default=119.0)
    parser.add_argument('--plant-degradation-model', choices=('early_life', 'linear'), default='early_life')
    parser.add_argument('--initial-soh', type=float, default=1.0)
    parser.add_argument('--initial-soc', type=float, help='Override SOC fraction before warmup')
    parser.add_argument('--trip-demand-model', choices=('auto', 'distance'), default='auto')
    parser.add_argument('--discharge-limit-kw', type=float, default=9.6)
    parser.add_argument('--adaptive-rainflow-gap', action='store_true')
    args = parser.parse_args()
    if args.smoke_minutes < 0:
        parser.error('smoke-minutes must be nonnegative')
    source_start = pd.Timestamp(args.mobility_source_start)
    if source_start.tzinfo is not None or source_start != source_start.floor('15min'):
        parser.error('mobility-source-start must be a naive source-local 15-minute timestamp')
    if not 0 <= args.mobility_history_days <= 30:
        parser.error('mobility-history-days must be between 0 and 30')
    if args.battery_replacement_cost_per_kwh <= 0:
        parser.error('battery-replacement-cost-per-kwh must be positive')
    if not 0 < args.discharge_limit_kw <= 11.5:
        parser.error('discharge-limit-kw must be in (0, 11.5]')
    if not 0 < args.initial_soh <= 1:
        parser.error('initial-soh must be in (0,1]')
    args.run_start = START
    if args.initial_soc is not None and not 0 <= args.initial_soc <= 1:
        parser.error('initial-soc must be in [0,1]')
    if args.smoke_start:
        if not args.smoke_minutes:
            parser.error('smoke-start requires smoke-minutes')
        stamp = pd.Timestamp(args.smoke_start)
        args.run_start = stamp.tz_localize(START.tz) if stamp.tz is None else stamp.tz_convert(START.tz)
        if not START <= args.run_start < END or args.run_start != args.run_start.floor('15min'):
            parser.error('smoke-start must be a 15-minute boundary inside the playback window')
    truth, quality, meters = prepare_measured_playback(args.measured_export)
    historical_cases = {'deterministic-milp', 'scenario-milp',
                        'deterministic-cvx', 'scenario-cvx', 'milp'}
    supporting_cuts = args.case == 'oracle-milp-cuts'
    termination_gap = 0.01
    cut_tolerance = 0.001 if supporting_cuts else None
    history_days = args.mobility_history_days if args.case in historical_cases else 0
    effective_mobility_forecast = ('perfect' if args.case in {'oracle-milp', 'oracle-cvx', 'oracle-milp-cuts'}
                                   else 'historical_hierarchical' if args.case in historical_cases
                                   else 'none')
    out = args.output_directory
    out.mkdir(parents=True, exist_ok=False)
    truth.to_csv(out/'truth.csv')
    quality.to_csv(out/'quality.csv', index_label='timestamp')
    meters.to_csv(out/'aligned_meters_w.csv', index_label='timestamp')
    settings = dict(start=str(START), end=str(END), score_start=str(SCORE_START),
        score_end=str(SCORE_END), case=args.case, mobility_forecast=effective_mobility_forecast,
        source=str(args.measured_export.resolve()), warmup_hours=24, cooldown_hours=24,
        diagnostic_smoke_minutes=args.smoke_minutes, actual_run_start=str(args.run_start),
        warmup_controller='selected_controller', cooldown_controller='selected_controller',
        reset_between_phases=False, forecast_tail='shorten', tariff='tou-winter-all-days',
        horizon_hours=20, control_minutes=15, plant_minutes=1,
        nominal_capacity_kwh_at_100_percent_soh=69.5,
        capacity_kwh_at_initial_soh=69.5*args.initial_soh, initial_soh=args.initial_soh,
        charge_limit_kw=11.5, discharge_limit_kw=args.discharge_limit_kw,
        trip_demand_model=args.trip_demand_model,
        terminal_energy_value_method='daily_mean',
        consumption_kwh_per_100_miles=24, comfort_soc=0.35,
        health_soc_min=0.20, health_soc_max=0.80,
        upper_soc=0.80, solver_time_limit_seconds=300, mip_relative_gap=termination_gap,
        supporting_cut_relative_tolerance=cut_tolerance,
        controller_degradation_enabled=supporting_cuts,
        adaptive_rainflow_gap=bool(args.adaptive_rainflow_gap),
        adaptive_rainflow_gap_schedule=(
            {'iterations_1_20': 0.01, 'iterations_21_50': 0.02,
             'iterations_51_99': 0.03, 'iteration_100_or_timeout_ceiling': 0.05}
            if args.adaptive_rainflow_gap else None),
        controller_degradation_model=('convex depth-only rainflow supporting cuts'
                                      if supporting_cuts else 'none'),
        degradation_model=('Matthews early-life SEI transform for plant/reporting'
                           if args.plant_degradation_model == 'early_life'
                           else 'linear capacity fade from accumulated reference damage'),
        sei_alpha=0.0575, sei_beta=121.0,
        battery_replacement_cost_per_kwh=args.battery_replacement_cost_per_kwh,
        requested_mobility=args.mobility_anchor_label,
        mobility_source_vehicle=args.mobility_vehicle,
        mobility_source_window_start=str(source_start),
        missing_soc_depletion_policy=args.missing_soc_depletion_policy,
        maximum_preceding_history_days=30,
        available_preceding_history_days=args.mobility_history_days,
        minimum_preceding_history_days_required=history_days,
        preceding_history_days_used=history_days,
        quality_counts={c:quality[c].value_counts().to_dict() for c in quality})
    (out/'settings.json').write_text(json.dumps(settings, indent=2)+'\n')
    if not args.run:
        print(f'Validated {len(truth)} minutes: {out}')
        return
    run(args, truth, settings)


def run(args, truth, settings):
    from examples.single_home_hems.run_ev_home_hub import build_argument_parser
    from examples.single_home_hems.run_whole_home_joint import _ev_inputs
    from examples.single_home_hems.single_home_hems.control_config import load_unified
    from examples.five_home_block.five_home_block.ev_schedule import build_ev_schedules
    from examples.five_home_block.five_home_block.ev_equipment import BidirectionalEV
    from examples.single_home_hems.single_home_hems.controllers.ev_home_hub import EVHomeHubController
    from examples.single_home_hems.single_home_hems.ev_study_forecasts import PerfectHomeHubForecast, PerfectOutsideHubForecast, PerfectMobilityEVForecast
    from examples.single_home_hems.single_home_hems.ev_scenarios import ScenarioEVForecast
    from examples.single_home_hems.single_home_hems.forecast import Forecast, PRICE_COLUMN
    from examples.single_home_hems.single_home_hems.rates import WinterTOURate
    from examples.single_home_hems.single_home_hems.home_hub_observation import observation_keys, HUB_POWER_KEY, TOTAL_POWER_KEY
    from examples.single_home_hems.single_home_hems.ev_study_metrics import ev_study_metrics
    options = build_argument_parser().parse_args([])
    options.ev_home_config, options.ev_control_config = args.ev_home_config, args.ev_control_config
    options.time_limit_seconds = 300
    options.mip_gap = 0.01
    options.ev_scenario_count = 5
    ev, control = _ev_inputs(options)
    initial_soc = 0.80 if args.case == 'baseline' else 0.35
    if args.initial_soc is not None:
        initial_soc = args.initial_soc
    convex_case = args.case in {'deterministic-cvx', 'scenario-cvx', 'oracle-cvx'}
    termination_gap = 0.01
    cut_tolerance = 0.001
    supporting_cuts = args.case == 'oracle-milp-cuts'
    ev_options = replace(
        ev.hems, horizon_hours=20, forecast_margin_hours=20,
        control_minutes=15, solver_time_limit_seconds=300,
        mip_relative_gap=termination_gap, rainflow_relative_tolerance=cut_tolerance,
        initial_soh=args.initial_soh, enable_degradation=supporting_cuts,
        capacity_fade_model=args.plant_degradation_model,
        rainflow_adaptive_gap=args.adaptive_rainflow_gap,
        degradation_method='rainflow' if supporting_cuts else 'none',
        consumption_kwh_per_km=24/100/1.609344,
        trip_demand_model=args.trip_demand_model,
        soc_depletion_reference_capacity_kwh=None,
        battery_model='power_loss', standby_vehicle_kw=0.015,
        charge_efficiency=0.93, discharge_efficiency=0.93,
        max_discharge_kw=args.discharge_limit_kw, comfort_soc_min=0.35,
        enforce_terminal_soc=True, v2h=True,
        health_soc_min=0.20, health_soc_max=0.80,
        source_vehicle=args.mobility_vehicle, source_start=args.mobility_source_start,
        history_days=args.mobility_history_days,
        missing_soc_depletion_policy=args.missing_soc_depletion_policy,
        battery_replacement_cost_per_kwh=args.battery_replacement_cost_per_kwh,
        formulation='convex' if convex_case else 'milp',
        solver='CLARABEL' if convex_case else 'GUROBI',
    )
    ev = replace(ev, capacity_kwh=69.5, charger_power_kw=11.5,
                 initial_soc_fraction=initial_soc, hems=ev_options)
    unified = load_unified(args.ev_home_config, args.ev_control_config, ROOT)
    home = replace(unified.neighborhood.homes[0], evs=(ev,))
    config = replace(unified.neighborhood, start_time=START, duration=END-START, homes=(home,))
    mobility = build_ev_schedules(config, home)
    name = f'EV_{ev.vehicle_id}'
    class AllDaysWinterTOU(WinterTOURate):
        @staticmethod
        def is_on_peak(timestamp):
            target = pd.Timestamp(timestamp)
            return 6 <= target.hour < 8 or 17 <= target.hour < 21
    rate = AllDaysWinterTOU('tou-winter')
    data = pd.DataFrame({PRICE_COLUMN:[rate.price_at(t) for t in truth.index]}, index=truth.index)
    oracle_case = args.case in {'oracle-milp', 'oracle-cvx', 'oracle-milp-cuts'}
    deterministic_case = args.case in {'deterministic-milp', 'deterministic-cvx'}
    scenario_case = args.case in {'scenario-milp', 'scenario-cvx'}
    mobility_mode = ('perfect' if oracle_case else 'scenario'
                     if deterministic_case or scenario_case else args.mobility_forecast_mode)
    scenario_count = 1 if oracle_case or deterministic_case else 5
    control['forecast'] = {**control['forecast'], 'scenario_count': scenario_count,
                           'scenario_method': 'tod_dow_state_hier_limit_persistence',
                           'prefix_control_intervals': 4,
                           'lookback_days': args.mobility_history_days}
    provider = (PerfectMobilityEVForecast(ev.vehicle_id) if mobility_mode == 'perfect'
                else ScenarioEVForecast(ev.vehicle_id, control))
    forecast = Forecast(data=data, ev_schedules=mobility, tariff_price_at=rate.price_at, providers={name:provider})
    optimized = args.case in {'milp', 'deterministic-milp', 'scenario-milp',
                              'deterministic-cvx', 'scenario-cvx',
                              'oracle-milp-cuts',
                              'oracle-milp', 'oracle-cvx'}
    controller = (EVHomeHubController(ev, PerfectHomeHubForecast(truth), PerfectOutsideHubForecast(truth),
        scenario_count=scenario_count,
        rate_structure='tou-winter', hub_mobility_split_policy='hold_parent_interval_coefficients') if optimized else None)
    plant = BidirectionalEV(ev, mobility[ev.vehicle_id], name=name, results_name=name,
        start_time=args.run_start, duration=END-args.run_start, time_res=pd.Timedelta(minutes=1),
        verbosity=7, save_results=False, save_status=False, schedule=pd.DataFrame(index=truth.index))
    plant.actual_backed_load = lambda: float(truth.at[plant.current_time, 'eligible_load_kw'])
    out = args.output_directory
    settings['effective_ev'] = asdict(ev)
    settings['effective_forecast'] = control['forecast']
    settings['initial_soc_fraction'] = initial_soc
    settings['battery_replacement_value_usd'] = ev.capacity_kwh * ev.hems.battery_replacement_cost_per_kwh
    settings['terminal_energy_value_method'] = 'daily_mean'
    if controller is not None:
        controller.terminal_energy_value_method = 'daily_mean'
    (out/'settings.json').write_text(json.dumps(settings, indent=2, default=str)+'\n')
    mobility[ev.vehicle_id].trips.to_csv(out/'mobility.csv', index=False)
    previous, records = None, []
    heuristic_charge_latched = False
    nominal = pd.Timedelta(hours=ev.hems.horizon_hours)
    times = truth.index[truth.index >= args.run_start]
    times = times[:args.smoke_minutes] if args.smoke_minutes else times
    try:
        # One persistent plant/controller pair: phase affects scoring only.
        for t in times:
            plant.prepare_boundary(t)
            forecast.ev_states.update({f'{name} SOC (-)':plant.soc, f'{name} SOH (-)':plant.soh,
                f'{name} Capacity (kWh)':plant.capacity, f'{name} Parked':plant.in_event})
            command = None
            if controller is not None:
                if controller.next_solve is None or t >= controller.next_solve:
                    horizon = remaining_horizon(t, nominal)
                    controller.horizon = horizon
                    controller.options = replace(controller.options, horizon_hours=horizon.total_seconds()/3600)
                    if hasattr(provider, 'forecast_length'):
                        provider.forecast_length = horizon
                command = controller.controls_for_step(t, previous, data.loc[t].to_dict(), forecast)[name]
            else:
                price = rate.price_at(t)
                target, request = None, 0.0
                if args.case == 'baseline':
                    target = 0.80
                elif args.case in {'charge-heuristic', 'v2h-heuristic'}:
                    if price == rate.discount_price_usd_per_kwh:
                        target = 0.80
                    elif price == rate.off_peak_price_usd_per_kwh:
                        target = 0.40
                    elif args.case == 'v2h-heuristic' and plant.soc > 0.35:
                        request = -ev.hems.max_discharge_kw
                if target is None:
                    heuristic_charge_latched = False
                elif plant.soc >= target:
                    heuristic_charge_latched = False
                elif plant.soc < target - 0.05:
                    heuristic_charge_latched = True
                if target is not None and heuristic_charge_latched:
                    remaining_kwh = (target-plant.soc)*plant.capacity
                    request = min(ev.charger_power_kw,
                                  remaining_kwh/(1/60*ev.hems.charge_efficiency))
                command = {'P Setpoint': request,
                           'Backed Load (kW)': float(truth.at[t, 'eligible_load_kw'])}
            raw = plant.update(command)
            power = float(raw[f'{name} Electric Power (kW)'])
            backed = truth.at[t,'hub_non_ev_kw']
            outside = truth.at[t,'outside_hub_with_resistance_kw']
            if power < -min(backed, ev.hems.max_discharge_kw)-1e-7:
                raise AssertionError('EV exceeded measured backing load')
            grid = backed+outside+power
            previous = {key:raw[key] for key in observation_keys(name) if key != HUB_POWER_KEY}
            previous[HUB_POWER_KEY] = backed+power
            if controller is not None:
                if controller.include_total_home_meter:
                    previous[TOTAL_POWER_KEY] = grid
                controller.observe_plant_step(t, previous)
            records.append({**raw, 'timestamp':t, 'grid_power_kw':grid,
                'hub_non_ev_kw':backed, 'outside_hub_kw':outside, PRICE_COLUMN:rate.price_at(t),
                'phase':'warmup' if t<SCORE_START else 'evaluation' if t<SCORE_END else 'cooldown'})
            if t.minute==0:
                print(f'{t}: SOC={plant.soc:.3f}', flush=True)
    finally:
        result = pd.DataFrame(records)
        result.to_csv(out/'minute_results.csv', index=False)
        if controller is not None:
            pd.DataFrame(controller.solve_history).to_csv(out/'solve_history.csv', index=False)
            pd.DataFrame(controller.action_history).to_csv(out/'action_history.csv', index=False)
            pd.DataFrame(controller.rainflow_iteration_history).to_csv(
                out/'rainflow_iteration_history.csv', index=False)
            controller.close()
    scored = result.loc[result.phase.eq('evaluation')].set_index('timestamp')
    if not scored.empty:
        metrics = ev_study_metrics(scored, name, health_soc_min=ev.hems.health_soc_min,
            health_soc_max=ev.hems.health_soc_max, comfort_soc_min=ev.hems.comfort_soc_min)
        metrics['electricity_cost_usd'] = float((scored.grid_power_kw*scored[PRICE_COLUMN]).sum()/60)
        power_col = f'{name} Electric Power (kW)'
        power = scored[power_col].astype(float)
        charging = power > 1e-6
        discharging = power < -1e-6
        metrics['charging_sessions_per_day'] = float((charging & ~charging.shift(fill_value=False)).sum()/7)
        metrics['discharging_sessions_per_day'] = float((discharging & ~discharging.shift(fill_value=False)).sum()/7)
        metrics['grid_effective_full_cycles_per_day'] = float(power.abs().sum()/60/(2*69.5*7))
        throughput_col = f'{name} Battery Throughput (kWh)'
        if throughput_col in scored:
            metrics['total_effective_full_cycles_per_day'] = float(scored[throughput_col].sum()/(2*69.5*7))
        metrics['complete_scored_week'] = len(scored)==7*24*60
        (out/'scored_metrics.json').write_text(json.dumps(metrics, indent=2)+'\n')
    print(f'Finished: {out}')


if __name__ == '__main__':
    main()
