GENERAL_BBOX_INSTRUCTION = (
    "Answer the visual grounding question. Return only a JSON array of bounding boxes. "
    "Each bounding box must be in [x1, y1, x2, y2] format, where x1 and y1 are the "
    "top-left corner and x2 and y2 are the bottom-right corner. Use normalized "
    "coordinates from 0 to 1000. Do not return [x, y, width, height]. "
    "Strictly follow the requested quantity and order. "
    "If there is no matching object, return []. Do not write any other text."
)

COT_BBOX_INSTRUCTION = (
    "Answer the visual grounding question. "
    "Put a short decision rationale inside <think> and </think>. "
    "The <think> block must not include coordinates or bounding boxes. "
    "Put the final bounding boxes inside <answer> and </answer>. "
    "The <answer> block must contain only a JSON array of [x1, y1, x2, y2] boxes "
    "with normalized coordinates from 0 to 1000. "
    "Strictly follow the requested quantity and order. "
    "If there is no matching object, put [] inside <answer>. "
    "Do not write any other text outside <think> or <answer>."
)

OPENAI_BBOX_INSTRUCTION = (
    "You are doing strict visual grounding. Return only a valid JSON array of bounding boxes. "
    "Each bounding box must be [x1, y1, x2, y2] with normalized coordinates from 0 to 1000. "
    "Return [] if no object fully satisfies every condition in the question. "
    "For positive matches, draw the tightest box around only the visible target object. "
    "Strictly follow the requested quantity and order. Do not write any other text."
)

GEMMA_BBOX_INSTRUCTION = (
    "Answer the visual grounding question. Return only a valid JSON array of "
    "bounding boxes. Each box must be [x1, y1, x2, y2] with normalized "
    "coordinates from 0 to 1000. Do not use Markdown code fences and do not "
    "write any explanation or other text. Strictly follow the requested "
    "quantity and order. If no object satisfies every condition, return []."
)

MODEL_PROMPTS = {
    "general": GENERAL_BBOX_INSTRUCTION,
    "qwen": GENERAL_BBOX_INSTRUCTION,
    "openai": OPENAI_BBOX_INSTRUCTION,
    "gemma": GEMMA_BBOX_INSTRUCTION,
    "kosmos2": "Locate the requested objects.",
    "grounding_dino": "",
}


def make_prompt(sample: dict, model_family: str, cot: bool = False) -> str:
    instruction = COT_BBOX_INSTRUCTION if cot else MODEL_PROMPTS[model_family]
    return f"{instruction}\nQuestion: {sample['query']}"
