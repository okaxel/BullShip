from pydantic import BaseModel, Field


class IntentAnalysis(BaseModel):

    is_followup_edit: bool = Field(
        description="True if the user is asking to tweak/rewrite the previous excuse. False if it's a new complaint."
    )
    complaint_summary: str = Field(description="Core technical or schedule issue being complained about.")
    target_audience: str = Field(description="Who will read the excuse (e.g., Manager, Client, Tech Lead, Colleague).")
    target_region: str = Field(default="us-east-1", description="Relevant cloud region or city if mentioned.")


class AuditDecision(BaseModel):

    passed: bool = Field(description="True if the excuse sounds plausible, polite, and sufficiently corporate.")
    feedback: str = Field(description="Specific instructions to improve tone or buzzword density if passed is False.")


