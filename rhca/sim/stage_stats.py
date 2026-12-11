"""Stage load statistics used by the reconfiguration rules.

The ratio of a stage is the remaining minimum work of its visible unfinished
operations (residual time for an operation in process) divided by the number
of cells that are legally configured and not awaiting an arriving resource.
Values are rounded to single precision, as in the first study, where the rules
read them from a float32 feature table.
"""

from __future__ import annotations

import numpy as np

from rhca.sim.entities import OperationStatus


def _cell_is_legal(inst, cell) -> bool:
    worker, robot = cell.configured_worker, cell.configured_robot
    if worker is None and robot is None:
        return False
    if robot is None:
        return bool(inst.worker_skill[worker][cell.stage])
    if worker is None:
        return bool(inst.robot_capability[robot][cell.stage])
    return bool(inst.hr_compatibility[worker][robot][cell.stage])


def stage_load_ratios(sim) -> list[float]:
    inst = sim.instance
    work = [0.0] * inst.num_stages
    for op in sim.operations:
        if not sim.orders[op.order_id].arrived or op.status == OperationStatus.DONE:
            continue
        if op.status != OperationStatus.PROCESSING:
            work[op.stage] += float(inst.minimum_processing_time(op.product_type, op.stage))
        elif op.assigned_cell is not None:
            busy_until = sim.cells[op.assigned_cell].busy_until
            if busy_until is not None:
                work[op.stage] += max(0.0, float(busy_until - sim.time))
    service = [0] * inst.num_stages
    for cell in sim.cells:
        in_transition = cell.reserved_worker is not None or cell.reserved_robot is not None
        if _cell_is_legal(inst, cell) and not in_transition:
            service[cell.stage] += 1
    return [
        float(np.float32(float(w) / max(1.0, float(n))))
        for w, n in zip(work, service, strict=True)
    ]
