"""New in 7.3: the three tools from 7.2 as an MCP server."""
import argparse
import json
from datetime import date
from typing import Annotated

from dotenv import load_dotenv
from filelock import FileLock
from mcp.server import MCPServer
from mcp.server.mcpserver import AcceptedElicitation, Elicit, ElicitationResult, Resolve
from pydantic import BaseModel

from tools import (PORTAL, REQUESTS, account, as_text, check_request, confirmation, name_of,
                   search_with, working_days)

NO = "The person decided not to submit the request."  # result for the model


class Confirmation(BaseModel):
    """What the question wants to know from the human: yes or no."""
    yes: bool


def submit(person, start, end, portal=PORTAL, requests=REQUESTS):
    """Writes the request as in 7.2 and returns it with the new remaining leave."""
    days = working_days(start, end)
    request = {"start": start.isoformat(), "end": end.isoformat(), "working_days": days}
    with requests.open("a", encoding="utf-8") as file:
        file.write(json.dumps({"person": person, **request}) + "\n")
    return {"requested": request, "remaining": account(person, portal, requests)["remaining"]}


def build_server(person, search, portal=PORTAL, requests=REQUESTS):
    """The server with the three tools. Who is signed in is decided at the start."""
    mcp = MCPServer("Northwind", log_level="WARNING")  # no INFO lines while loading

    # @mcp.tool builds name and schema from the function, the description is the one from 7.2.

    @mcp.tool(description="Searches the handbook of Northwind Ltd. "
                          "Returns a checked answer with sources.")
    def search_handbook(question: str) -> str:
        answer, sources = search(question)
        return as_text({"answer": answer, "sources": sources})

    @mcp.tool(description="Returns the leave account of the signed-in person: "
                          "entitlement, taken, requested and remaining.")
    def remaining_leave() -> str:
        return as_text(account(person, portal, requests))

    def ask_about(start: date, end: date) -> Confirmation | Elicit[Confirmation]:
        """The question to the human. Only a valid request gets as far as the question."""
        if check_request(person, date.today(), start, end, portal, requests) is not None:
            return Confirmation(yes=False)  # no question, the tool reports the error
        return Elicit(confirmation(name_of(person, portal), start, end), Confirmation)

    @mcp.tool(description="Requests leave for the signed-in person in the HR portal. "
                          "The person is asked beforehand.")
    def request_leave(
        start: date, end: date,
        answer: Annotated[ElicitationResult[Confirmation], Resolve(ask_about)],
    ) -> str:
        # Two programs mean two server processes and one file: checking and writing are
        # under a lock, otherwise both submit the same request.
        with FileLock(f"{requests}.lock"):
            error = check_request(person, date.today(), start, end, portal, requests)
            if error:  # the safety lies in the tool, as in 7.2
                return as_text(error)
            match answer:
                case AcceptedElicitation(data=Confirmation(yes=True)):  # only a clear yes
                    return as_text(submit(person, start, end, portal, requests))
                case _:  # no, cancelled or yes: false
                    return as_text({"not_requested": NO})

    return mcp


def main():
    parser = argparse.ArgumentParser()
    # Who is signed in is decided at the start, not by the model.
    parser.add_argument("--person", default="alex")
    args = parser.parse_args()
    from assistant import Assistant  # loads the models and connects to Qdrant

    load_dotenv()
    build_server(args.person, search_with(Assistant("everyone"))).run()


if __name__ == "__main__":
    main()
