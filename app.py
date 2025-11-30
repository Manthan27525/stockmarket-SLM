import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

model_paths = {
    "GPT-2": "model/finance_gpt2_model",
    "FLAN-T5": "model/finance_flan_t5_model",
    "BART": "model/finance_bart_model",
}


@st.cache_resource
def load_model(model_name):
    path = model_paths[model_name]

    if model_name == "GPT-2":
        model = AutoModelForCausalLM.from_pretrained(path)
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(path)

    tokenizer = AutoTokenizer.from_pretrained(path)
    return model, tokenizer


def format_prompt(question, extra_input=""):
    return f"""
You are a financial expert. Explain clearly and simply.

Question: {question}
Extra Info: {extra_input if extra_input else "N/A"}

Answer:
"""

def remove_repetition(text):
    sentences = text.split(". ")
    cleaned = []
    for s in sentences:
        if s not in cleaned:
            cleaned.append(s)
    return ". ".join(cleaned)


def generate_answer(model_name, question, extra_input=""):
    model, tokenizer = load_model(model_name)
    prompt = format_prompt(question, extra_input)

    inputs = tokenizer(prompt, return_tensors="pt")

    if model_name == "GPT-2":
        outputs = model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=True,
            top_k=50,
            top_p=0.92,
            temperature=0.7,
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

        decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer = decoded.replace(prompt, "").strip()

    elif model_name == "FLAN-T5":
        outputs = model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=True,
            temperature=0.8,
            top_p=0.9,
        )
        answer = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()


    elif model_name == "BART":
        outputs = model.generate(
            **inputs,
            max_new_tokens=120,
            num_beams=4,
            early_stopping=True,
        )
        answer = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

    else:
        answer = "Model not found."

    answer = remove_repetition(answer)
    answer = answer.replace("Question:", "").replace("Extra Info:", "").strip()

    return answer


st.set_page_config(page_title="Finance AI Assistant", page_icon="📈")
st.title("📈 Finance & Stock Market AI Assistant")
st.write("Ask any finance-related question and get a clear explanation!")

model_choice = st.selectbox("Choose your model:", ["GPT-2", "FLAN-T5", "BART"])
question = st.text_area("Enter your question:")
extra_input = " "

if st.button("Generate Answer"):
    if question.strip() == "":
        st.warning("Please enter a question!")
    else:
        with st.spinner("Generating response..."):
            response = generate_answer(model_choice, question, extra_input)
        st.subheader("🧠 AI Response:")
        st.write(response)

st.markdown("---")
st.write("Developed for educational and research purposes.")
