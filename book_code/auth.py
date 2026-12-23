import jwt
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPBearer

from bucket import TokenBucket

KEY, buckets = "load-this-from-a-secret-manager", {}
app, bearer = FastAPI(), HTTPBearer()

def user(token=Depends(bearer)) -> dict:
    try:
        return jwt.decode(token.credentials, KEY, algorithms=["HS256"],
                          audience="rag-api", options={"require": ["exp", "sub"]})
    except jwt.PyJWTError:
        raise HTTPException(401, "invalid token")

def limited(claims: dict = Depends(user)) -> dict:
    bucket = buckets.setdefault(claims["tenant"], TokenBucket(rate=5, capacity=10))
    if not bucket.allow():
        raise HTTPException(429, "too many requests", headers={"Retry-After": "1"})
    return claims

@app.get("/ask")
def ask(q: str, claims: dict = Depends(limited)):
    # The filter comes from the token. The client cannot change it.
    return {"question": q, "filter": {"tenant": claims["tenant"],
                                      "groups": claims.get("groups", [])}}
