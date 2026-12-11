"""Distance demand must agree in the nonlinear plant and MPC at varying SOH."""
from dataclasses import replace
import pandas as pd
import math
from examples.five_home_block.five_home_block.ev_equipment import BidirectionalEV
from examples.five_home_block.five_home_block.ev_schedule import EVSchedule
from examples.single_home_hems.single_home_hems.controllers.ev import EVMPCController, EVHorizon
from test.test_ev_v2h import vehicle, forecast, EVPlantTests


def test_distance_energy_independent_of_soh_and_source_soc(soh=.925):
    ev = replace(vehicle(battery_model='power_loss', trip_demand_model='distance',
                         initial_soh=soh, consumption_kwh_per_km=24/160.9344,
                         standby_vehicle_kw=0), capacity_kwh=69.5,
                 initial_soc_fraction=.8)
    start = pd.Timestamp('2018-01-01')
    # Deliberately contradictory negative source depletion must be ignored.
    schedule = EVSchedule(pd.DataFrame([dict(departure=start+pd.Timedelta(minutes=1),
        arrival=start+pd.Timedelta(minutes=2), distance_km=160.9344,
        arrival_net_soc_depletion_pp=-90.)]), start, start+pd.Timedelta(hours=2), {})
    horizon = EVHorizon.from_forecast(EVMPCController(ev), start, forecast(ev, schedule))
    assert math.isclose(horizon.trip_kwh.sum(), 24.)
    plant = BidirectionalEV(ev_config=ev, mobility=schedule, start_time=start,
        duration=pd.Timedelta(hours=1), time_res=pd.Timedelta(minutes=1),
        verbosity=7, save_results=False)
    rows = [EVPlantTests().step(plant, 0) for _ in range(3)]
    name = plant.results_name
    assert math.isclose(rows[2][f'{name} Trip Energy (kWh)'], 24.)
    assert math.isclose(rows[2][f'{name} End SOC (-)'], .8-24/(69.5*soh))


def test_distance_schedule_needs_no_soc_measurement():
    ev = vehicle(battery_model='power_loss', trip_demand_model='distance')
    start = pd.Timestamp('2018-01-01')
    schedule = EVSchedule(pd.DataFrame([dict(departure=start+pd.Timedelta(minutes=1),
        arrival=start+pd.Timedelta(minutes=2), distance_km=10.)]), start,
        start+pd.Timedelta(hours=2), {})
    demand = schedule.demand(.2, soc_depletion_capacity_kwh=ev.hems.soc_depletion_capacity_kwh(10))
    assert math.isclose(demand.energy_kwh.iloc[0], 2.)


if __name__ == '__main__':
    for soh in (1., .925, .8):
        test_distance_energy_independent_of_soh_and_source_soc(soh)
    test_distance_schedule_needs_no_soc_measurement()
    print('Four distance-demand checks passed')
