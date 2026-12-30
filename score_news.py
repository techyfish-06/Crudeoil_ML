from typing import Literal
import pandas as pd
from pydantic import BaseModel, Field
from google import genai


class HeadlineScore(BaseModel):
    row_id: int
    score: float = Field(description="Oil price impact from -1.0 (bearish) to +1.0 (bullish)")
    tone: Literal["Bullish", "Bearish", "Neutral"]
    reason: str = Field(description="Short 1-sentence reason for the oil price impact")


class ScoreBatch(BaseModel):
    items: list[HeadlineScore]


df = pd.read_csv("news.csv")
lines = [
    f"{i}. [{row['date']}] {row['headline']} ({row['source']})"
    for i, row in df.iterrows()
]

prompt = (
    "Score each headline for its expected short-term impact on global Brent crude oil prices.\n"
    "- Scale: -1.0 (strongly bearish / pushes prices down) to +1.0 (strongly bullish / pushes prices up); 0.0 = neutral/mixed.\n"
    "- Higher supply, sanction waivers, falling tensions, or weak demand are bearish.\n"
    "- Supply cuts, attacks on tankers or energy infrastructure, sanctions, or war risk are bullish.\n"
    "- Return one item per row_id below.\n\n"
    + "\n".join(lines)
)

client = genai.Client()  # reads GEMINI_API_KEY automatically
interaction = client.interactions.create(
    model="gemini-3.1-flash-lite",
    input=prompt,
    response_format={
        "type": "text",
        "mime_type": "application/json",
        "schema": ScoreBatch.model_json_schema(),
    },
)

parsed = ScoreBatch.model_validate_json(interaction.output_text)
scores_df = pd.DataFrame([item.model_dump() for item in parsed.items])
out = df.merge(scores_df, left_index=True, right_on="row_id").drop(columns=["row_id"])
out["score"] = out["score"].clip(-1.0, 1.0).round(2)
out.to_csv("news_scored.csv", index=False)
print(out[["date", "score", "tone", "headline"]].to_string(index=False))