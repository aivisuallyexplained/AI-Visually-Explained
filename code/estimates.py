"""Every number used in the video. EXAMPLE sizes for a ChatGPT / Claude-style assistant, not any company's real figures."""
DAU=10e6; MSG=10; PEAK=3; DAY=86400
IN,OUT=2000,400                 # tokens read / written per message (average, example)
day=DAU*MSG; avg=day/DAY; peak=avg*PEAK
print(f"messages/day {day/1e6:.0f}M  avg {avg:,.0f}/s  peak {peak:,.0f}/s")
wr=peak*OUT; rd=peak*IN
print(f"peak tokens written {wr/1e6:.2f}M/s  read {rd/1e6:.2f}M/s")
SPEED=25; secs=OUT/SPEED
print(f"full answer {secs:.0f}s at {SPEED} tok/s; chats being written at peak {peak*secs:,.0f}")
# one server = 8 GPUs x 80 GB, 70B-class model in 8 bits
ONE,BATCH,READ=80,8000,50000    # tokens/s per server: one chat at a time, batched writing, reading (example)
print(f"servers one-at-a-time {wr/ONE:,.0f}; batched {wr/BATCH:,.0f}; gain {BATCH/ONE:.0f}x; chats per server {BATCH/SPEED:.0f}")
HIT=.75
s_dec=wr/BATCH; s_pre=rd/READ; s_pre2=rd*(1-HIT)/READ
print(f"reading servers {s_pre:.0f} -> with {HIT:.0%} prefix hits {s_pre2:.0f}; new tokens per message {IN*(1-HIT):.0f}")
tot=(s_dec+s_pre2)*1.3
EASY,SMALL=.6,.1; mix=EASY*SMALL+(1-EASY); fin=tot*mix; gpus=fin*8; PRICE=2.5
print(f"write+read {s_dec+s_pre2:.0f}, +30% spare {tot:.0f} servers = {tot*8:,.0f} GPUs, ${tot*8*PRICE*24:,.0f}/day")
print(f"routing factor {mix:.2f} -> {fin:.0f} servers = {gpus:,.0f} GPUs, ${gpus*PRICE*24:,.0f}/day, ${gpus*PRICE*24/day:.5f}/message, 1000 messages ${gpus*PRICE*24/day*1000:.2f}")
# KV cache, Llama-3-70B shape: 80 layers, 8 KV heads x 128 dims, 2 bytes, keys + values
kv=2*80*8*128*2; print(f"KV per token {kv/1e6:.3f} MB")
ctx=IN+OUT; free=640*.9-70
print(f"free memory {free:.0f} GB; reserve 8,192 tokens = {8192*kv/1e9:.2f} GB -> {free/(8192*kv/1e9):.0f} chats; actual {ctx} tokens = {ctx*kv/1e9:.2f} GB -> {free/(ctx*kv/1e9):.0f} chats")
print(f"128k chat {128000*kv/1e9:.0f} GB; 10,000 tokens {10000*kv/1e9:.2f} GB")
t=500; n=50; print(f"{n} turns of {t} tokens: re-read {t*n*(n+1)/2:,.0f} tokens in total; last turn {t*n:,}")
b=dict(network=60,gateway=20,load_chat=10,safety=40,route_queue=50,read=100,first_token=40)
print("first word ms",sum(b.values()),b,"| without prefix cache", sum(b.values())+300)
sz=3e3; print(f"storage {day*sz/1e9:.0f} GB/day, {day*sz*365/1e12:.0f} TB/year; rows at peak {peak*2:,.0f}/s; x10 {peak*20:,.0f}/s")
print(f"10x traffic: {fin*10:,.0f} servers"); print(f"99.9% = {30*24*60*.001:.0f} min down/month")
print(f"weights: 70B x 2 bytes = {70*2} GB, x 1 byte = {70} GB")
