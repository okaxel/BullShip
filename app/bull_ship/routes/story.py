from asyncio import get_running_loop

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from langchain_core.language_models.chat_models import BaseChatModel

from app.bull_ship.llm.manager import ModelManager
from app.bull_ship.story.text import select_random_words, write_prompt


story_router = APIRouter(tags=["story"])


class StoryResponse(BaseModel):
    """Response model for generating a story."""

    story: str = Field(..., description="The text of the generated story.")
    words: list[str] = Field(..., description="The words used in the story.")


@story_router.get("/story", response_model=StoryResponse,
                  summary="Generate a Story")
async def generate_story(request: Request,
                         llm: BaseChatModel = Depends(ModelManager.get_llm)):
    """Generate a story using random words.
    
    Arguments:
        request (Request): The FastAPI request object.
        llm (BaseChatModel): The language model to use for story generation.

    Returns:
        StoryResponse: The generated story and the words used.
    """

    random_words = select_random_words()
    prompt = write_prompt(random_words).format_messages()
    loop = get_running_loop()
    response = await loop.run_in_executor(request.app.state.executor,
                                          llm.invoke, prompt)
    return StoryResponse(story=str(response.content), words=random_words)