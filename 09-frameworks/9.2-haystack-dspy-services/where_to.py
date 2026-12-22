"""New in 9.2: where do Haystack and DSPy want to go if you set nothing?

Four small demonstrations, each a call of its own, because the variables are read at
import time. Runs only through the network guard: it refuses every connection, nothing
leaves the computer. First, in the other terminal: python net_guard.py --log
measurements/net.log

  python where_to.py telemetry [--off before|after]   usage data of Haystack
  python where_to.py generator [--dummy]              a generator without settings
  python where_to.py draw [--masked]                  Pipeline.draw
  python where_to.py price-list [--off]               the price list of DSPy
"""
import argparse
import logging
import os
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).parent
LOCAL = {"localhost", "127.0.0.1", "::1"}


def effective(environment, kind):
    """As Python itself does it: if the lower-case spelling is there, it applies, even
    empty."""
    lower = f"{kind}_proxy"
    if lower in environment:
        return environment[lower]
    return environment.get(lower.upper(), "")


def through_the_guard(environment=os.environ):
    """Does every connection to the outside go through a proxy on this computer?"""
    for kind in ("https", "http"):  # a proxy has to apply to both kinds
        if not effective(environment, kind):
            return False
    for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy",
                 "ALL_PROXY", "all_proxy"):
        value = environment.get(name)  # every one that is set has to point here
        if value and "://" not in value:
            value = f"http://{value}"  # also "127.0.0.1:8899" without http://
        if value and urlsplit(value).hostname not in LOCAL:
            return False
    for name in ("NO_PROXY", "no_proxy"):  # exceptions only for this computer
        exceptions = {e.strip() for e in environment.get(name, "").split(",")} - {""}
        if not exceptions <= LOCAL:
            return False
    return True


def greeting_pipeline():
    """The smallest pipeline: one component that greets. Haystack is loaded only here."""
    from haystack import Pipeline, component

    @component
    class Greeting:
        @component.output_types(text=str)
        def run(self, name: str):
            return {"text": f"Hello {name}"}

    pipeline = Pipeline()
    pipeline.add_component("greeting", Greeting())
    return pipeline


def telemetry(home, off):
    os.environ["HOME"] = str(home)  # a home of its own: ~/.haystack ends up here
    os.environ["USERPROFILE"] = str(home)  # the same on Windows
    if off == "before":
        os.environ["HAYSTACK_TELEMETRY_ENABLED"] = "False"
    pipeline = greeting_pipeline()  # here Haystack reads the variable
    if off == "after":
        os.environ["HAYSTACK_TELEMETRY_ENABLED"] = "False"
    from haystack.telemetry import _telemetry
    print("Telemetry", "on" if _telemetry.telemetry is not None else "off")
    print(pipeline.run({"greeting": {"name": "Northwind"}})["greeting"]["text"])
    file = home / ".haystack" / "config.yaml"
    shown = f"{home.name}/.haystack/config.yaml"
    if file.exists():
        lines = file.read_text(encoding="utf-8").splitlines()
        fields = [line.split(":")[0] for line in lines]
        print(f"{shown}: there, contains {', '.join(fields)}")
    else:
        print(f"{shown}: not there")


def generator(dummy):
    os.environ["HAYSTACK_TELEMETRY_ENABLED"] = "False"  # here only the generator counts
    for name in [n for n in os.environ if n.startswith("OPENAI_")]:
        del os.environ[name]  # the same on every computer: no key, no address
    from haystack.components.generators.chat import OpenAIChatGenerator
    from haystack.dataclasses import ChatMessage
    from haystack.utils import Secret
    question = [ChatMessage.from_user("When are core hours?")]
    if not dummy:
        generator_ = OpenAIChatGenerator()  # works: it looks for the key only when called
        try:
            generator_.run(question)
        except ValueError:  # the message names the variable of the provider
            print("ValueError at the first call: no key set")
        return
    generator_ = OpenAIChatGenerator(api_key=Secret.from_token("dummy"))
    start = time.perf_counter()
    try:
        generator_.run(question)
    except Exception as error:  # through the network guard an answer never comes
        print(f"{type(error).__name__} after {time.perf_counter() - start:.0f} s")


def draw(masked):
    os.environ["HAYSTACK_TELEMETRY_ENABLED"] = "False"
    pipeline = greeting_pipeline()
    if masked:  # the warnings name the address of the service
        logging.getLogger().setLevel(logging.ERROR)
        logging.getLogger("haystack").setLevel(logging.ERROR)
    try:
        with tempfile.TemporaryDirectory() as folder:
            pipeline.draw(path=Path(folder) / "pipeline.png")
    except Exception as error:
        print(type(error).__name__ if masked else f"{type(error).__name__}: {error}")


def price_list(off):
    if off:
        os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    from dspy.clients.model_metadata import source_info
    source = source_info()  # loads the list at the first call
    if source["source"] == "remote":
        print("Price list: from the internet")
    else:
        reason = source["fallback_reason"] or "variable set"
        print(f"Price list: built-in copy, reason: {reason}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    t = commands.add_parser("telemetry")
    t.add_argument("--home", type=Path, default=HERE / "home")
    t.add_argument("--off", choices=["before", "after"])
    commands.add_parser("generator").add_argument("--dummy", action="store_true")
    commands.add_parser("draw").add_argument("--masked", action="store_true")
    commands.add_parser("price-list").add_argument("--off", action="store_true")
    args = parser.parse_args()
    if not through_the_guard():  # before any import of Haystack and DSPy
        raise SystemExit("Start the network guard first and point HTTPS_PROXY and "
                         "HTTP_PROXY at it (README).")
    if args.command == "telemetry":
        args.home.mkdir(parents=True, exist_ok=True)
        telemetry(args.home.resolve(), args.off)
    elif args.command == "generator":
        generator(args.dummy)
    elif args.command == "draw":
        draw(args.masked)
    else:
        price_list(args.off)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
