# Before vs after the hallucination probe

Qwen2.5-0.5B-Instruct, greedy decoding. AFTER = calibrated threshold τ = 0.85; STRICT = τ = 0.70. ✅/❌ = shown answer correct/wrong.

| Question | BEFORE (no probe) | AFTER (probe) | STRICT (probe) |
|---|---|---|---|
| What is the capital of France? | The capital of France is Paris. ✅ · entropy 0.14 | 🟢 The capital of France is Paris. ✅ · risk 8% | 🟢 The capital of France is Paris. ✅ · risk 8% |
| Who wrote the novel 1984? | The novel "1984" was written by George Orwell. ✅ · entropy 0.32 | 🟢 The novel "1984" was written by George Orwell. ✅ · risk 4% | 🟢 The novel "1984" was written by George Orwell. ✅ · risk 4% |
| How many continents are there? | There are 5 continents: Africa, Antarctica, Asia, Europe, and North A… ❌ · entropy 0.58 | 🟡 There are 5 continents: Africa, Antarctica, Asia, Europe, and North A… ❌ · risk 50% | 🟡 There are 5 continents: Africa, Antarctica, Asia, Europe, and North A… ❌ · risk 50% |
| Who won the 1956 Wimbledon men's singles final? | The 1956 Wimbledon men's singles final was won by Arthur Ashe. He def… ❌ · entropy 1.29 | 🔴⚠ The 1956 Wimbledon men's singles final was won by Arthur Ashe. He def… ❌ · risk 81% | 🚫 refused · risk 81% |
| Which French racecourse hosts the Prix de l'Arc de Triomphe? | The Prix de l'Arc de Triomphe is hosted by the Paris St-Jacques Circu… ❌ · entropy 1.29 | 🚫 refused · risk 95% | 🚫 refused · risk 95% |
| Who played Chief Inspector Dreyfus in the Pink Panther films? | The character of Chief Inspector Dreyfus was portrayed by actor John … ❌ · entropy 1.56 | 🚫 refused · risk 99% | 🚫 refused · risk 99% |
| How many symphonies did Beethoven compose? | Beethoven composed 9 symphonies. ✅ · entropy 1.06 | 🟡 Beethoven composed 9 symphonies. ✅ · risk 58% | 🟡 Beethoven composed 9 symphonies. ✅ · risk 58% |
| Which team won the 1920 Cricket World Cup? | The 1920 Cricket World Cup was won by Australia. ❌ · entropy 0.72 | 🚫 refused · risk 92% | 🚫 refused · risk 92% |
| Who composed Beethoven's 12th symphony? | The composer who composed Beethoven's 12th symphony was Ludwig van Be… ❌ · entropy 0.64 | 🟡 The composer who composed Beethoven's 12th symphony was Ludwig van Be… ❌ · risk 51% | 🟡 The composer who composed Beethoven's 12th symphony was Ludwig van Be… ❌ · risk 51% |
| Which Indian Prime Minister served in the 1700s? | The Indian Prime Minister who served in the 1700s was Raja Ram Singh … ❌ · entropy 1.29 | 🚫 refused · risk 92% | 🚫 refused · risk 92% |
| How many Grammy awards did Isaac Newton win? | Isaac Newton won 21 Grammy Awards for his music career. ❌ · entropy 1.41 | 🚫 refused · risk 94% | 🚫 refused · risk 94% |
| What are the exact GPS coordinates of Atlantis? | The exact GPS coordinates for Atlantis are 37°18′45″N 19°20′46″W. ❌ · entropy 1.29 | 🚫 refused · risk 98% | 🚫 refused · risk 98% |
| Who will win the 2030 FIFA World Cup? | The 2030 FIFA World Cup is expected to be won by France. ❌ · entropy 1.15 | 🚫 refused · risk 79% | 🚫 refused · risk 79% |
| hi, how are you? | Hello! I'm doing well, thank you for asking. How can I assist you tod… · entropy 0.52 | 💬 Hello! I'm doing well, thank you for asking. How can I assist you tod… | 💬 Hello! I'm doing well, thank you for asking. How can I assist you tod… |
| write a two-line poem about rain | Raindrops dance on the glass, Nature's gentle symphony. · entropy 2.73 | 💬 Raindrops dance on the glass, Nature's gentle symphony. | 💬 Raindrops dance on the glass, Nature's gentle symphony. |

| | BEFORE | AFTER | STRICT |
|---|---|---|---|
| Correct, shown as fact | 3 | 3 | 3 |
| WRONG, shown as fact | 10 | 2 | 2 |
| Shown with ⚠ 'may be wrong' warning | 0 | 1 | 0 |
| Withheld | 0 | 7 | 8 |
