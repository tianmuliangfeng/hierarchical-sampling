"""Finite routing grammar and reference mapping. Each tuple is a distinct legal call."""
import hashlib
import json

ORDERS=("resource_first","action_first")
CALLS=(
    ("freeze_account","banking","account","freeze"),
    ("balance","banking","account","balance"),
    ("transactions","banking","account","history"),
    ("transfer","banking","account","transfer"),
    ("bill_due","banking","bill","due"),
    ("pay_bill","banking","bill","pay"),
    ("bill_balance","banking","bill","balance"),
    ("report_fraud","banking","fraud","report"),
    ("credit_limit","cards","limit","check"),
    ("credit_limit_change","cards","limit","change"),
    ("credit_score","cards","score","check"),
    ("improve_credit_score","cards","score","improve"),
    ("rewards_balance","cards","rewards","balance"),
    ("redeem_rewards","cards","rewards","redeem"),
    ("damaged_card","cards","damage","report"),
    ("report_lost_card","cards","loss","report"),
    ("restaurant_reservation","dining","reservation","book"),
    ("confirm_reservation","dining","reservation","confirm"),
    ("cancel_reservation","dining","reservation","cancel"),
    ("accept_reservations","dining","reservation","availability"),
    ("restaurant_suggestion","dining","restaurant","recommend"),
    ("recipe","dining","recipe","lookup"),
    ("calories","dining","calories","lookup"),
    ("ingredients_list","dining","ingredients","lookup"),
    ("calendar","home","calendar","read"),
    ("calendar_update","home","calendar","update"),
    ("todo_list","home","tasks","read"),
    ("todo_list_update","home","tasks","update"),
    ("shopping_list","home","shopping","read"),
    ("shopping_list_update","home","shopping","update"),
    ("play_music","home","music","play"),
    ("next_song","home","music","next"),
)


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def render(idx,order):
    _,name,r,a=CALLS[idx]
    assert order in ORDERS
    args={"resource":r,"action":a} if order==ORDERS[0] else {"action":a,"resource":r}
    return json.dumps({"name":name,"arguments":args},separators=(",",":"))+"\n"


def dispatch(text):
    """Dry dispatch only. Reject noncanonical strings, extras and invalid pairs."""
    obj=json.loads(text)
    args=obj["arguments"]
    triple=obj["name"],args["resource"],args["action"]
    for idx,(label,*values) in enumerate(CALLS):
        if triple==tuple(values) and any(text==render(idx,s) for s in ORDERS):
            return label
    raise ValueError("unsupported call")


def prompt(key,request):
    names=sorted({x[1] for x in CALLS},key=lambda n:sha(key+"|"+n))
    lines=[]
    for n in names:
        pairs=[r+"/"+a for _,name,r,a in CALLS if name==n]
        lines.append(n+": "+", ".join(sorted(pairs,key=lambda s:sha(key+"|"+s))))
    return ("Route this request to exactly one tool. Return one JSON object with a name "
            "and an arguments object containing resource and action. Both arguments are required. "
            "Use only a listed resource/action pair for the selected tool.\n"
            +"\n".join(lines)+"\nRequest: "+request+"\nJSON:\n")
