# 大模型 RL 微调原理与完整训练流程

RL 微调训练的是模型的**生成策略**。模型对同一道题采样若干个回答，奖励函数分别打分，训练器把这些分数变成梯度，提高较好回答在相似条件下出现的概率。你的 Qwen2.5-0.5B 对话记忆项目已经实际跑过这一闭环。下文从一条生成记录出发，把每个中间量、它的数学含义和代码位置连起来。

阅读顺序是策略梯度 → 一次 GRPO 更新 → PPO 和 DPO → 实验排查。如果在边读边练，打开 `/home/zxr/memory_rl_interview` 的 `train.py`，并以 `runs/0.5b/full.BXWtaxqq/` 的产物核对数字。训练入口见项目里的 [run.sh](run.sh)。

# 一　RL 微调在后训练中的位置

| 阶段 | 模型实际读取的数据 | 优化目标 | 本项目对应 |
| --- | --- | --- | --- |
| 预训练 | 大规模文本 token | 根据前缀预测下一 token | Qwen 权重已提供 |
| SFT | prompt 和示范回答 | 提高标准回答 token 的条件概率 | 教模型输出带证据的 JSON |
| 奖励建模 | 同一 prompt 下的人类偏好对，或带标注的评分数据 | 学出能给新回答评分的奖励模型 | 用 Python 规则直接评分，省去此阶段 |
| 在线 RL | prompt、模型当场采样的回答、回答的奖励 | 提高高奖励回答的期望出现概率 | 以 SFT adapter 为起点，做 GRPO |
| 独立评估 | 固定留出题和固定解码设置 | 测量模型回答表现 | 对比原始 Instruct、SFT、GRPO |

你的起点是 Qwen2.5-0.5B-Instruct，它已经做过指令训练。这里的 SFT 是针对新任务再训练一次，为 GRPO 提供能输出合规回答的起点。以人类偏好训练奖励模型，再用 RL 更新策略，是经典的 RLHF 路线。用可执行规则判对错的一类常称 RLVR，即 *Reinforcement Learning with Verifiable Rewards*。奖励来源和优化算法可以独立选择。GRPO 可以吃规则分，也可以吃学出的奖励模型分。 [InstructGPT](https://arxiv.org/abs/2203.02155) · [DeepSeekMath §4](https://arxiv.org/html/2402.03300v3#S4) · [DeepSeek-R1](https://arxiv.org/abs/2501.12948)

```mermaid
flowchart TD
    A["训练题和初始 SFT 策略"] --> B["采样回答和记录生成 token"]
    B --> C["Verifier 或奖励模型打分"]
    C --> D["算优势和旧策略 log-prob"]
    D --> E["当前策略重新前向并计算 loss"]
    E --> F["反传和 optimizer step"]
    F --> B
    F --> G["保存 checkpoint 并做独立评估"]
```

# 二　语言模型为什么能做强化学习

## 状态、动作与奖励

模型收到 prompt（题目和对话历史）后，每生成一个 token 就做一次决策。第 t 步的状态是 prompt 加上前 t−1 个已生成 token，动作是选下一个 token，策略是词表上的概率分布。追加 token 会进入下一状态。生成 EOS 或到达长度上限后结束，单轮任务由 verifier 对完整回答给一个终局分。带工具的多轮任务还会收到环境返回的 observation，轨迹要保留模型动作与环境文本的边界。

给定 prompt x，回答 y 的概率是每一步条件概率的乘积。相加的是 log-prob：

$$
\log \pi_\theta(y\mid x)
= \sum_{t=1}^{T} \log \pi_\theta(y_t\mid x,y_{<t})
$$

我们想提高从模型里实际抽到好答案的概率。设奖励为 R，对 prompt 和模型采样共同取期望：

$$
J(\theta)=\mathbb E_{x,\,y\sim\pi_\theta(\cdot\mid x)}[R(x,y)]
$$

## 不可微的 Python 判分怎样产生梯度

固定 prompt，把期望写成对回答的加权和，权重就是策略概率。对概率求导时用恒等式 ∇π = π∇log π。这样可以用采到的回答近似求期望梯度：

$$
\begin{aligned}
\nabla_\theta J
&=\mathbb E\!\left[R(x,y)\,\nabla_\theta\log\pi_\theta(y\mid x)\right] \\
&=\mathbb E\!\left[R(x,y)\sum_t\nabla_\theta\log\pi_\theta(y_t\mid x,y_{<t})\right]
\end{aligned}
$$

采样产生离散 token，评分可以是 JSON 解析、测试用例或数据库结果。把采到的 token 当作固定索引，从当前模型 logits 中取这些 token 的 log-prob，再通过 log-prob 反传。**奖励充当权重，梯度经过策略。** 为便于解释，上式写的是直接对策略采样的基本形式。实际训练会加 baseline、用采样版本和训练版本的概率比率，并可能加正则项。 [PPO 论文 §2](https://arxiv.org/abs/1707.06347)

直接用终局奖励作为权重，估计会受题目难度和抽样影响。常用的改进是用**优势值**表示表现比预期好多少。优势为正的回答得到提高概率的梯度方向，为负则相反。对终局奖励任务，本项目给同一回答的有效 token 使用同一个优势。这样可以用最终结果训练，代价是信号较粗，无法直接指出是哪一个 token 导致答案正确或错误。

# 三　准备数据、SFT 与奖励

## 数据划分和输出协议

项目用结构化事件生成历史，再推导 `answer` 与 `evidence`，避免人工标注中的歧义。SFT 240 条带标准回答。RL 训练池 400 条包含 prompt 和评分所需的 gold 字段。训练调用模型时输入只有 prompt，gold 由 verifier 读取。Dev 80 条用于诊断和选配置，Test 120 条与 OOD 60 条用于后续验证。OOD 同时改变措辞模板和历史长度，因此适合看迁移表现，无法单独归因到某一种变化。

先固定 ID 和切分，检查同一事件序列及其改写是否跨集合。评估先确定输出协议与解码设置。这个项目中，删除题的标准输出是 `{"answer":null,"evidence":"r04"}` 一类形式，保留删除证据。从未设置才是两个字段都为 null。理解这个区别，才能解释后面的奖励与错误样本。

## SFT 是在标准答案上做最大似然

SFT 用 teacher forcing。预测第 t 个答案 token 时，前面都是标准答案 token。项目的 loss 只聚合回答位置。问题仍参与模型前向，影响答案预测。训练标签中的 `-100` 用于忽略损失。推理时模型一步一步接着自己生成的前缀写，因而训练 token accuracy 和生成成功率衡量的是不同事情。 [TRL SFT Trainer](https://huggingface.co/docs/trl/sft_trainer)

$$
L_{\mathrm{SFT}}
=-\frac{1}{\sum_{i,t} m_{i,t}}
\sum_{i,t}m_{i,t}\log\pi_\theta(y^*_{i,t}\mid x_i,y^*_{i,<t})
$$

在真实的 `sft/loss_mask.json` 中，一条样本有 **197** 个位置。开头 **180** 个标签为 `-100`，后面 **17** 个参与监督，包括 JSON 末尾、`<|im_end|>` 和换行。训练和推理用同一 tokenizer 与 chat template。生成时给 prompt 加 assistant 起始标记，模型接着生成答案。

本项目使用 LoRA，冻结原权重 W，在指定线性层训练低秩增量。配置是 `r=8`、`lora_alpha=16`，只挂在 Q、V 投影层。日志显示 **540,672** 个可训练参数，占加载后参数的 **0.1093%**。LoRA 节约可训练梯度和优化器状态。模型仍需要加载底座权重，前向和生成也仍有激活与 KV cache 开销。 [LoRA 论文](https://arxiv.org/abs/2106.09685)

$$
W_{\mathrm{eff}}=W+\frac{\alpha}{r}BA,
\quad A\in\mathbb R^{r\times d_{\mathrm{in}}},
\quad B\in\mathbb R^{d_{\mathrm{out}}\times r}
$$

## Verifier 与奖励函数

先定义判分器，再挑优化算法。项目里的 `grade` 从回答读取三个布尔量，分别表示 JSON 合法、答案正确、答案与证据都正确。训练给阶梯分，离线评估仍独立报告三项。这样可以追踪模型是在改进格式、答案还是证据。

| 生成结果 | 奖励 |
| --- | ---: |
| JSON 非法，含额外文本、重复键或字段类型错 | 0 |
| 合法 JSON，答案错 | 0.05 |
| 答案对，证据错 | 0.70 |
| 答案和证据都对 | 1.00 |

分级奖励能在四条回答都没有全对时提供学习信号。也要检查模型拿高分的方式。例如删除题中 `{"answer":null,"evidence":null}` 拿 0.70，因此模型可以频繁省略证据并仍获得较高的部分分。先测试格式、边界条件和分项判分，再做预采样，统计全零组、全对组和混合奖励组。

# 四　解剖一次真实的 GRPO 更新

## 步骤 1　同一道题采样多条回答

从训练池抽题，用当前策略采样。单卡配置 `num_generations=4`，每题 4 条。每个训练 micro-batch 是 2 条 completion，累积 4 次做一次 optimizer step。该配置每批生成 8 条，即 **2 道题 × 4 条**。有的 micro-batch 里只放了组的一部分，所以在拆反传小批之前要收齐同题的完整奖励组。本实验 50 次更新一共采样了 **100 道训练题、400 条回答**，训练池共 400 道题，所以日志末尾显示 `epoch=0.25`。

生成受温度、采样分布、结束符和最大生成长度控制。在线训练用随机采样探索，Dev 主指标用贪心解码测试单次表现。默认采样上限是 64 个新 token。长度到上限时，应额外记录截断。是否将截断样本计入策略 loss 取决于 trainer 配置，具体检查 completion mask。 [TRL 采样、批次与截断设置](https://huggingface.co/docs/trl/grpo_trainer)

## 步骤 2　同题奖励变成相对优势

GRPO 的终局奖励版本用同题组的均值做基线。本项目还用组内样本标准差缩放，分母加小常数防止除零。和本题其他回答比，超过组均值就得到正优势。四条奖励相同时，所有优势都为零。整组全对和整组全错都可能如此。 [DeepSeekMath §4.1.2](https://arxiv.org/html/2402.03300v3#S4.SS1) · [TRL 奖励缩放](https://huggingface.co/docs/trl/grpo_trainer)

$$
\bar R=\frac{1}{G}\sum_{j=1}^{G}R_j,
\qquad
A_i=\frac{R_i-\bar R}{s(R_1,\ldots,R_G)+\delta}
$$

正式实验第 1 步的 `rl-0290` 是删除题，gold 是 `{"answer":null,"evidence":"r04"}`。实际四条如下：

| 采样序号 | answer | evidence | 奖励 | 优势 |
| --- | --- | --- | ---: | ---: |
| 1 | 绿茶 | r01 | 0.05 | −0.866 |
| 2 | null | null | 0.70 | +0.866 |
| 3 | 绿茶 | r01 | 0.05 | −0.866 |
| 4 | null | r03 | 0.70 | +0.866 |

组均值为 **0.375**，样本标准差约 **0.37528**。同一题中两条重复回答可以被独立采到，它们分别参与计分。该组没有一条完全正确，但让「答 null」比「答绿茶」更常见的梯度信号仍然存在。训练器此时看不到正确的 `r04` 示例，因为该批生成里没有采到它。只凭这一组的奖励，两个 0.70 的错误证据之间也无法得到优劣排序。

## 步骤 3　按采样 token 重算 log-prob

生成阶段只要采出回答。训练时把 **同一批** prompt 和 completion 拼起来再做一次可微前向。从形如 `[B, T, V]` 的 logits 得到 log-softmax，再按 token ID gather 出形如 `[B, T]` 的 log-prob。因为模型预测下一个 token，预测位置与目标 token 需要错开一位。只保留有效 completion token 的损失。第一个 completion token 的预测来自 prompt 的最后一个有效位置。

| 张量或记录 | 逻辑形状 | 用途 |
| --- | --- | --- |
| prompt 与 completion IDs | B × 总序列长度 | 训练前向的上下文与已采到的动作 |
| completion mask | B × completion 长度 | 只对生成且有效的位置聚合，排除 padding |
| 当前与采样策略 log-prob | 各 B × completion 长度 | 计算策略更新所用的概率比率 |
| reward 与 advantage | 各 B | 每条回答一个值，优势沿 token 维广播 |
| reference log-prob | B × completion 长度 | 启用 KL 时用于估计相对 reference 的偏离 |

B 表示当前处理的回答数，V 表示词表大小。实际实现可只计算需要的 logits 或分块 gather，从而减少峰值显存。单轮任务要核对 EOS 和 padding 掩码。多轮任务也要确认工具返回的文本只作为上下文，训练只归因到模型控制的动作。

## 步骤 4　计算概率比率与 clipping

每个生成 token 的概率比率是当前策略概率除以采样时策略概率。用 log-prob 相减再取指数更方便。使用旧策略的概率可以衡量这条轨迹上的选词行为在更新后改变了多少：

$$
\rho_{i,t}(\theta)
=\exp\bigl(\ell_{\theta,i,t}-\ell_{\mathrm{old},i,t}\bigr),
\qquad
u_{i,t}=\min\!\left(\rho_{i,t}A_i,\,
\operatorname{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)A_i\right)
$$

以 ε=0.2 为例。优势 +1 时，把一个好 token 的概率涨到旧值的 1.3 倍，目标这一项上限为 1.2。优势 −1 时，把坏 token 概率降到旧值的 0.7 倍，目标取 −0.8，继续降的方向没有额外收益。比率仍可越界，clipping 去掉的是继续沿这两个方向变化的目标收益。代码还可能使用 gradient clipping，后者直接限制梯度范数。 [PPO 的 clipped objective](https://arxiv.org/abs/1707.06347)

## 步骤 5　区分 actor、old policy 和 reference

| 角色 | 更新频率 | 用途 |
| --- | --- | --- |
| Actor，当前策略 | 每次 optimizer step | 产生待训练的 log-prob，接收梯度 |
| Old policy，rollout 的行为策略 | 随采样批次刷新 | 给该批轨迹的比率提供分母 |
| Reference，参考策略 | 经典设置中冻结 | 用 KL 约束策略长期漂移，常取初始 SFT |
| Verifier 或 reward model | 单独设定，本项目规则固定 | 衡量输出质量并给奖励 |
| Critic，价值模型 | PPO 中与策略一起训练 | 估计状态的未来回报，帮助构造优势 |

TRL 中常见的 sampled KL 项用 d 表示 reference 的 log-prob 减当前 log-prob。对当前策略采样并满足共同支持条件时，这个估计量的期望对应前向 KL。它只度量分布偏离，正确性仍由奖励或评估任务定义。本项目 `beta=0`，因此主要实验没有加 KL 项。 [DeepSeekMath 的 KL 估计](https://arxiv.org/html/2402.03300v3#S4.SS1) · [TRL GRPO](https://huggingface.co/docs/trl/grpo_trainer)

$$
d_{i,t}=\ell_{\mathrm{ref},i,t}-\ell_{\theta,i,t},
\qquad
k_{i,t}=e^{d_{i,t}}-d_{i,t}-1
$$

## 步骤 6　把目标变成 loss 并反向传播

训练器最小化负的策略目标，再加可选的 KL 正则。项目显式配置 `loss_type="grpo"`，先对每条回答的有效 token 取均值，再对回答取均值。还会按梯度累积设置缩放。Dr. GRPO 使用固定长度分母并讨论组标准差缩放引起的偏差。更换聚合方式会改变长短回答对梯度的权重，解读实验时要看具体配置。 [TRL 的损失变体](https://huggingface.co/docs/trl/grpo_trainer) · [Dr. GRPO](https://arxiv.org/html/2503.20783v2)

$$
L=-\frac{1}{B}\sum_{i=1}^{B}
\frac{\sum_t m_{i,t}\,[u_{i,t}-\beta k_{i,t}]}{\sum_t m_{i,t}}
$$

**为什么正式实验的 GRPO loss 约为零，还能更新参数？** 本实验每批 rollout 用一轮更新。匹配的 TRL 路径将当前 log-prob 的 detach 作为这批数据的旧值，因此前向比率等于 1。同题优势的和近似为 0，相加的 loss 标量也近似为 0。反向时，旧值已 detach，当前 log-prob 仍在计算图中。不同回答的 log-prob 梯度不同，所以正负项的梯度可以不抵消。看 `grad_norm` 和 adapter 差值，才能区分「loss 数字抵消」与「真的没有有效梯度」。

累积完四个 micro-batch 的梯度后，optimizer 更新 LoRA，学习率调度器向前一步，下一批用新策略生成。保存最终 adapter 和 tokenizer 供推理。需要恢复训练时还要用带优化器、调度器和训练步数的 checkpoint。

# 五　PPO、GRPO 与 DPO 怎么区分

## PPO 用 critic 估计每步优势

PPO 的 actor 一样可以用概率比率和 clipping。标准 actor–critic 训练还拟合价值函数 V(s)，估计从当前前缀继续生成能得到多少回报。以终局输出打分为例，很多中间步没有直接奖励。GAE 将多个时间距离的 TD 残差按折扣加权，平衡估计的偏差与方差。终止状态的后续价值设为零，截断时是否 bootstrap 要按环境定义处理。 [PPO](https://arxiv.org/abs/1707.06347) · [GAE](https://arxiv.org/abs/1506.02438)

$$
\delta_t=r_t+\gamma V(s_{t+1})-V(s_t),
\qquad
\widehat A_t=\sum_{l\geq 0}(\gamma\lambda)^l\delta_{t+l}
$$

经典 RLHF 通常先拟合一个奖励模型。对同一个 x，标注者选出更好的回答 y+ 和较差的 y−。常见训练目标让奖励模型给 y+ 更高的分，形式为对 `sigmoid(R+ − R−)` 取负对数。PPO 阶段用这个评分器衡量**新生成**的回答。奖励模型评分和 critic 对未来回报的估计是两套不同的量。 [InstructGPT 的奖励建模与强化学习](https://arxiv.org/abs/2203.02155)

## GRPO 用同题组作为参照

GRPO 用多条同题回答的奖励构造优势，省下了额外训练 critic 的成本，也增加了每题多次生成的开销。G 较大可以更常采到有区分的回答，同时消耗更多生成 token。组内奖励饱和时，增加步数也可能重复看到零优势。对于可自动验证、单轮回复有足够采样多样性的任务，GRPO 是容易观察完整训练链路的选择。 [DeepSeekMath](https://arxiv.org/html/2402.03300v3#S4.SS1)

## DPO 用固定偏好对直接优化

标准 DPO 通常用已经收集好的 `prompt / chosen / rejected`，在每个训练 batch 中计算两条回答的序列 log-prob。它提高策略给 chosen 相对 rejected 的 log-prob 差，并用冻结 reference 的差校准。这个形式从 KL 正则的偏好优化目标推导出来。训练过程省去了边训练边 rollout 的 PPO 或 GRPO 循环。 [DPO 原论文](https://arxiv.org/abs/2305.18290) · [TRL DPO Trainer](https://huggingface.co/docs/trl/dpo_trainer)

$$
L_{\mathrm{DPO}}=-\mathbb E\log\sigma\!\left(
\beta\left[
(\log\pi_\theta(y^+\mid x)-\log\pi_\theta(y^-\mid x))
-(\log\pi_{\mathrm{ref}}(y^+\mid x)-\log\pi_{\mathrm{ref}}(y^-\mid x))
\right]\right)
$$

| 手里的数据或反馈 | 可以先考虑的路线 |
| --- | --- |
| 有标准示范答案，希望掌握任务和输出格式 | SFT |
| 有固定 chosen/rejected，希望优化偏好 | DPO |
| 有可执行 verifier，希望策略从自己的回答反馈中学习 | GRPO 可直接使用这些奖励 |
| 有在线交互和较长轨迹，需要估计前缀的未来回报 | 带价值模型的 PPO 是一种选择 |

# 六　怎么读训练日志和判定实验有效

## 从工程正确走到任务有效

| 要确认的问题 | 对应证据 |
| --- | --- |
| 真的是在正确的策略上更新吗 | base、tokenizer、SFT adapter 对齐。验证可训练参数、有效 token、梯度和权重差值 |
| 有没有可学习的奖励差别 | 看 reward 分布、同分组比例和真实四条回答，分清全零、统一部分分、全对和混合 |
| 是否学会了任务 | 用同一 Dev 评估原始 Instruct、SFT 和 GRPO。报告 JSON 合法率、答案准确率、联合准确率和场景分母 |
| 是否能跨样本与设置泛化 | 冻结配置和 checkpoint 后跑 Test/OOD。多种子复验时报告波动和训练预算 |
| 训练速度花在哪里 | 区分自回归生成、reward、训练前后向和同步。记录生成 token 数、截断率与吞吐 |

训练日志的均值是**本批 rollout** 的均值，题目换了就会受难度和场景构成影响。比较真正的能力变化，优先用同一批固定评估题和同一解码设置。按题对齐三阶段结果，数错变对和对变错，比分别解释两次准确率更直接。

## 你的短流程和正式实验

短流程只跑 2 步 SFT 和 2 步 RL。16 条 RL 生成全部拿 0 分，4 个组的优势都为 0，梯度为 0，SFT 与 GRPO adapter 权重逐张量相同。这说明流程能跑到保存和评估，也展示了奖励无区分时训练会发生什么。

正式实验用了 2 个 SFT epoch，再跑 50 步 GRPO。100 个采样组中 71 个有混合奖励，50 步中 46 步有非零梯度，adapter 确实变了。80 道 Dev 题中，SFT 和 GRPO 的 JSON 合法率都是 100%。答案正确从 46 道升至 53 道，联合正确从 28 道升至 29 道。逐题看有 8 道联合指标从错变对，7 道从对变错。正确答案有值的 40 道中，误答 null 从 11 道增加到 21 道。这一现象与部分分偏向先答对 null 的解释相容，因果仍需要单独做奖励消融。

原始 Instruct 的严格 JSON 合法是 0/80。它的部分输出包含可读的答案，评估按协议给格式不合规的输出计错。这个结果适合说明 SFT 对**协议遵守**的作用。Dev 单次联合分的 1 道差值只描述本次结果。Test 与 OOD 仍是独立检验。

## 常见现象及排查顺序

| 日志或结果 | 优先检查 |
| --- | --- |
| policy loss 近零，grad norm 也为零 | 先看每组奖励是否全同，再检查有效 completion mask、LoRA 的可训练参数、适配器加载和学习率 |
| policy loss 近零，grad norm 非零 | 对照 `num_iterations`、组内中心化和 detach，确认策略参数是否改变 |
| `frac_reward_zero_std` 很高 | 分清全错、全对和统一部分分。检查模板、任务难度、采样多样性和奖励设计 |
| reward 变高，联合准确率基本持平 | 对齐同一 Dev 样本，检查部分分、短答案偏好、任务构成、误答 null 和证据错误 |
| 生成容易截断或回答变长 | 先查 EOS、生成上限、截断比例，再看 reward 与长度的关系及 loss 的聚合方式 |
| 梯度或更新不稳定 | 查溢出、学习率、梯度裁剪、clip ratio。用了外部采样引擎时也查训练与推理策略的版本和 log-prob 差异 |

# 七　按代码顺序读自己的实验

1. 从 `data.py` 选一道覆盖或删除题，手推 gold，指出 prompt 中的信息和评估器专用字段。
2. 读 `train.py` 的 `sft`，打开 `sft/loss_mask.json`，指认最后一个问题 token、最先监督的回答 token 和 EOS。
3. 读 `grade` 与 `reward`，手算 `rl-0290` 的 4 个分和优势。对应的原始行在 `grpo/completions/completions_00001.parquet`。
4. 读 `grpo` 的配置，画出「2 道题、8 条回答、四次梯度累积和一次更新」，解释 actor、old 与 ref。再查 `grpo/history.json` 中的一条零梯度和一条非零梯度记录。
5. 读 `evaluate` 的三路重载和 `eval/dev_summary.json`。从逐题输出中选一例「从未设置变对」和一例「有记录却被答成 null」，把错误与奖励逐项对上。

面试时可以用一个真实组串起整套流程。先解释模型如何生成，接着写出策略比率和组内优势，最后用 Dev 的逐题结果回答「训练确实发生了，任务表现具体变了什么」。这样每个原理都可以回到代码、张量或实测记录。
