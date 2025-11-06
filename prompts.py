from typing import List

answer_letter_long = """"Question: {question}
{choices_text}
Answer with a single letter (A, B, C, or D) and no explanation. You answer should start with "Answer: " and be followed by the letter of the answer you choose. Do not include any other text in your response."""

answer_letter_short = """"Question: {question}
{choices_text}
Answer with a single letter (A, B, C, or D) and no explanation."""

answer_letter_base = """Question: {question}

{choices_text}

Answer: The correct answer is """

answer_math = """Question: {question}
The final answer MUST BE put in \\boxed{{}} and no explanation."""

answer_math_qwen = """Question: {question}
ONLY return the final result in LaTeX with no words.
The result MUST be wrapped inside \\boxed{{...}}."""


answer_math_base = """Question: What is $2 + 3$?
Answer: \\boxed{{5}}

Question: What is $10 \\div 2$?
Answer: \\boxed{{5}}

Question: {question}
Answer: \\boxed{{"""

answer_human_eval = '''
Please continue to complete the function. You are not allowed to modify the given code and do the completion only. Please return all completed function in a codeblock. Here is the given code to do completion:
{question}
'''

answer_llama_math = '''
Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n{question}\n\n### Response:\n
'''

answer_ultramedical = '''
Question: {question}
Answer with a single letter (A, B, C, or D) and no explanation.
'''

answer_medqa = '''
Question: {sent1}
A. {ending0}
B. {ending1}
C. {ending2}
D. {ending3}
Your answer should start with "Answer: " and be followed by the letter of the answer you choose. Do not include any other text in your response.
'''


def format_choices(choices: List[str]) -> str:
    return "\n".join([f"{chr(65+i)}. {choice}" for i, choice in enumerate(choices)])

def format_choices_base(choices: List[str]) -> str:
    return "\n".join([f"({chr(65+i)}) {choice}" for i, choice in enumerate(choices)])


