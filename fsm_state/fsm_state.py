#!/usr/bin/env python3
import argparse
import json

from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.r1.loco.r1_loco_api import ROBOT_API_ID_LOCO_GET_FSM_ID
from unitree_sdk2py.r1.loco.r1_loco_client import LocoClient


STATES = {
    0: "zero torque",
    1: "damp",
    4: "stance",
    701: "lie to stand",
    702: "stand to lie",
    811: "start",
}


def read_state(client: LocoClient) -> int:
    # The R1 Python client registers this RPC but omits the getter method.
    code, payload = client._Call(ROBOT_API_ID_LOCO_GET_FSM_ID, "{}")
    if code != 0:
        raise SystemExit(f"Could not read FSM state (SDK code {code}).")
    try:
        state = json.loads(payload)["data"]
        if type(state) is not int:
            raise ValueError
    except (ValueError, KeyError, TypeError):
        raise SystemExit(f"Unexpected FSM reply: {payload!r}") from None
    print(f"Current FSM state: {state} ({STATES.get(state, 'unknown')})")
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description="Read or change the Unitree R1 locomotion FSM state.")
    parser.add_argument("network_interface", nargs="?", default="en6", help="DDS interface (default: en6)")
    parser.add_argument("--set", dest="target", type=int, choices=STATES,
                        help=", ".join(f"{key} = {name}" for key, name in STATES.items()))
    args = parser.parse_args()

    ChannelFactoryInitialize(0, args.network_interface)
    client = LocoClient()
    client.SetTimeout(5.0)
    client.Init()
    current = read_state(client)
    if args.target is None or current == args.target:
        return
    code = client.SetFsmId(args.target)
    if code != 0:
        raise SystemExit(f"Request for state {args.target} failed (SDK code {code}).")
    print(f"Robot accepted request for {args.target} ({STATES[args.target]}).")
    read_state(client)


if __name__ == "__main__":
    main()
