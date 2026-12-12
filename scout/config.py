"""Central settings. Read once at import; tests monkeypatch these module attributes."""
import os

from dotenv import load_dotenv

load_dotenv()

MAX_CLARIFY_ROUNDS = 2   # after this many pauses we stop asking and proceed with assumptions
MAX_RETRIES = 2          # "broaden and fetch again" at most twice (per the spec)
MIN_POSTINGS = int(os.getenv("MIN_POSTINGS", "15"))   # below this many relevant postings -> broaden
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "40"))       # postings per LLM analysis call
MAX_TOOL_CALLS = 8       # guard rail on how many search calls the model may make per fetch
DEFAULT_COUNTRY = os.getenv("DEFAULT_COUNTRY", "in")
DEFAULT_TARGET = 100     # target number of postings per search plan

# Countries the Adzuna API supports.
ADZUNA_COUNTRIES = {
    "at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "gb", "in", "it",
    "mx", "nl", "nz", "pl", "sg", "us", "za",
}
COUNTRY_CURRENCY = {
    "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL", "ca": "CAD", "ch": "CHF",
    "de": "EUR", "es": "EUR", "fr": "EUR", "gb": "GBP", "in": "INR", "it": "EUR",
    "mx": "MXN", "nl": "EUR", "nz": "NZD", "pl": "PLN", "sg": "SGD", "us": "USD",
    "za": "ZAR",
}
