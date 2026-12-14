"""Engineering probes restricted to development and validation, no API calls."""
import argparse
from pathlib import Path
from time import perf_counter
from statistics import fmean

from rhca.config import project
from rhca.episode import instance, terminal, mean_tardiness, simulate
from rhca.sim.env import AssemblyEnv
from rhca.study import benchmark, verify
from rhca.util import immutable
from pce2.policy import Responsive
from pce_rework.method import anchors


def episode(task):
    spec,opts=task
    start = perf_counter()
    if opts is None:
        out=simulate(spec,{"program":list(anchors())[7]})[0]
        return [out["z"],out["decision_ms"]/out["events"],{}]
    case=instance(spec)[0]
    env=AssemblyEnv(project())
    env.reset(case)
    policy=Responsive(opts)
    policy.reset(env)
    for count in range(1,20001):
        state,_,done,_=env.step(policy.act(env))
        if done:
            orders = terminal(state,len(case.orders))
            return [mean_tardiness(orders),1000*(perf_counter()-start)/count,dict(policy.counters)]
    raise RuntimeError("Event limit")


OPTIONS = [None,{},{"replace":False},{"wait":0.},{"forecast":0,"capacity":0.12,"flow":.05},
           {"capacity":2.,"forecast":3,"travel":.05},{"capacity":0.,"buffer":0.,"window":0,"wait":0.},
           {"capacity":.2,"forecast":1,"flow":.4,"buffer":.25}]


def check(home,workers,name):
    cases=benchmark.panel("validation")
    cases+= [c for c in benchmark.panel("development") if c["parameters"]["scenario"]=="D4"]
    cases.sort(key=lambda c:-c["parameters"]["instance_parameters"]["J"])
    tasks=[(c,o) for c in cases for o in OPTIONS]
    results=verify._map(episode,tasks,workers)
    for i,opts in enumerate(OPTIONS):
        rows=results[i::len(OPTIONS)]
        print(i,opts,[round(fmean(r[0] for r,c in zip(rows,cases) if c["instance_id"].startswith(prefix)),4)
                      for prefix in ("validation","development")],
              round(fmean(r[1] for r in rows),3),flush=True)
    immutable(home/(name+".json"),{"options":OPTIONS,"cases":[c["instance_id"] for c in cases],"outcomes":results})


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--base",type=Path,required=True)
    cli.add_argument("--workers",type=int,default=1)
    cli.add_argument("--name",default="probe")
    args=cli.parse_args()
    check(args.base,args.workers,args.name)
