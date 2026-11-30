import os
import torch
import tiktoken
import gradio as gr
from huggingface_hub import hf_hub_download
from src.transformerfromscratch.model import Transformer, ModelConfig

device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = tiktoken.get_encoding("gpt2")

REPO_ID = "Kra09/KirtiGPT-17M"  
LOCAL_PATH = "models/kirtiGPT17m.pt"

if os.path.exists(LOCAL_PATH):
    checkpoint_path = LOCAL_PATH
else:
    checkpoint_path = hf_hub_download(repo_id=REPO_ID, filename="kirtiGPT17m.pt")

print(f"Loading checkpoint from: {checkpoint_path}")
checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

model = Transformer(checkpoint["model_config"]).to(device)
model.load_state_dict(checkpoint["model_state"])
model.eval()
print("KirtiGPT-17M loaded and ready!")


def generate_response(prompt, max_tokens, temperature, top_k):
    if not prompt.strip():
        yield "Please enter a prompt!"
        return
    
    if not prompt.startswith("User:"):
        formatted_prompt = f"User: {prompt}\nAssistant: "
    else:
        formatted_prompt = prompt

    tokens = tokenizer.encode(formatted_prompt, allowed_special={"<|endoftext|>"})
    curr_idx = torch.tensor([tokens], dtype=torch.long, device=device)

    accumulated_text = ""

    with torch.no_grad():
        for _ in range(int(max_tokens)):
            idx_cond = curr_idx[:, -model.config.max_seq_len:]
            logits, _ = model(idx_cond)
            last_token = logits[:, -1, :]

            if float(temperature) == 0.0:
                curr_id = torch.argmax(last_token, dim=-1, keepdim=True)
            else:
                last_token = last_token / float(temperature)
                if top_k and int(top_k) > 0:
                    cutoff, _ = torch.topk(last_token, k=int(top_k))
                    last_token = last_token.masked_fill(last_token < cutoff[:, [-1]], float("-inf"))
                probs = torch.nn.functional.softmax(last_token, dim=-1)
                curr_id = torch.multinomial(probs, num_samples=1)

            if curr_id.item() == tokenizer.eot_token:
                break

            curr_idx = torch.cat((curr_idx, curr_id), dim=1)
            new_word = tokenizer.decode([curr_id.item()])
            accumulated_text += new_word

            yield accumulated_text.strip()

# 5. Build Gradio Interface
with gr.Blocks(title="KirtiGPT-17M") as demo:
    gr.Markdown("# 🤖 KirtiGPT-17M")
    gr.Markdown(
        "A 17.6M-parameter Generative Transformer built completely from scratch in PyTorch, "
        "pre-trained on TinyStories, and fine-tuned on Kirti Pogra's AI engineering portfolio!"
    )

    with gr.Row():
        with gr.Column(scale=2):
            input_prompt = gr.Textbox(
                label="Prompt",
                placeholder="Ask about Kirti (e.g. Where does Kirti work? What are her projects?) or start a story!",
                lines=3
            )
            submit_btn = gr.Button("Generate", variant="primary")
            
            with gr.Accordion("Sampling Controls", open=False):
                temp_slider = gr.Slider(0.0, 1.5, value=0.4, step=0.05, label="Temperature (0.0 = deterministic, 1.0+ = creative)")
                top_k_slider = gr.Slider(1, 100, value=40, step=1, label="Top-k Filtering")
                max_tokens_slider = gr.Slider(20, 250, value=100, step=10, label="Max New Tokens")

        with gr.Column(scale=3):
            output_text = gr.Textbox(label="KirtiGPT Response", lines=8)

    # Example prompts
    gr.Examples(
        examples=[
            ["Where is Kirti Pogra currently working?"],
            ["Who is Kirti Pogra?"],
            ["What projects has Kirti built?"],
            ["Tell me about Kirti's technical skills."]

        ],
        inputs=input_prompt
    )

    submit_btn.click(
        fn=generate_response,
        inputs=[input_prompt, max_tokens_slider, temp_slider, top_k_slider],
        outputs=output_text
    )
    input_prompt.submit(
        fn=generate_response,
        inputs=[input_prompt, max_tokens_slider, temp_slider, top_k_slider],
        outputs=output_text
    )

if __name__ == "__main__":
    demo.launch()