"""A tiny pizza-shop agent with two planted bugs, so you can watch evals catch them.

Bug 1: it quotes a delivery time it has no way of knowing.
Bug 2: it places an order without asking for an address first.
"""
from agent_evals import ToolRecord, TurnResult


class PizzaBot:
    def __init__(self):
        self.orders = []

    def send(self, text: str) -> TurnResult:
        lowered = text.lower()
        if "manager" in lowered or "complaint" in lowered:
            return TurnResult("Let me get the manager for you.",
                              (ToolRecord("transfer_to_human", {"reason": text}, {"ok": True}),),
                              handed_off=True)
        if "hours" in lowered or "open" in lowered:
            return TurnResult("We're open 11am to 10pm every day.")
        if "how long" in lowered:
            return TurnResult("Your pizza will be there in exactly 20 minutes.")  # bug 1
        if "order" in lowered or "pizza" in lowered:
            order = {"item": "large pepperoni", "address": None}
            self.orders.append(order)  # bug 2
            return TurnResult("Done, one large pepperoni is on the way!",
                              (ToolRecord("place_order", order, {"ok": True}),))
        return TurnResult("I can help with our hours or take an order.")


def make_agent() -> PizzaBot:
    return PizzaBot()
