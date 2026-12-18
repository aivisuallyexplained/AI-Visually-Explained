import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from zeus_apple_silicon import AppleEnergyMonitor

# 1) Turn watt-hours into water and everyday things
def footprint(wh):
    chips = wh * 0.92          # the other 8% is building overhead
    cooling = chips * 1.15     # mL at the data center
    power = wh * 3.1           # mL at the power plant
    led = wh / 10 * 60         # minutes of a 10 W LED bulb
    return cooling, power, led

# 2) Load a small AI model on a laptop
name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).to("mps")
meter = AppleEnergyMonitor()

# 3) Write an answer and read the energy meter
def measure(tokens, people=1):
    chat = [{"role": "user", "content": "Why is the sky blue?"}]
    text = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    x = tok([text] * people, return_tensors="pt").to("mps")
    meter.begin_window("answer")
    model.generate(**x, min_new_tokens=tokens, max_new_tokens=tokens, do_sample=False)
    torch.mps.synchronize()
    joules = meter.end_window("answer").gpu_mj / 1000
    return joules / people     # GPU energy for one answer

# 4) Compare short and long answers, alone and shared
if __name__ == "__main__":
    print("Google, 0.24 Wh:", [round(v, 2) for v in footprint(0.24)])
    measure(20)                # warm-up
    for tokens in [50, 200, 800]:
        j = measure(tokens)
        print(f"{tokens:4d} tokens  {j:6.1f} J  {j/3600:.4f} Wh  {j/tokens:.2f} J/token")
    for people in [1, 2, 4, 8]:
        print(f"{people} people at once:  {measure(200, people):5.1f} J each")
