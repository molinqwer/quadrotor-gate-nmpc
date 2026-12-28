# 05　PPO 如何学习选时和横向修正

[项目首页](../README.md) · [状态估计](01-estimation.md) · [轨迹规划](02-planning.md) · [刚体动力学](03-dynamics.md) · [NMPC](04-nmpc.md) · **PPO**

决策变量是第二门的到达时刻与横向目标。轨迹生成、四旋翼控制仍由前面三章的算法负责。训练时使用理想跟踪近似，部署后再用 MuJoCo 和 NMPC 检验这个近似带来的差距。

## 5.1　一条训练轨迹有哪些决策

令 $t$ 为决策序号。$t=0$ 对应 2.70 s 的选时。若通过周期预测验证，训练环境用规则优化器的第一次修正近似后续轨迹，回合在选时后结束。否则继续做 7 次横向决策，剩余时间依次为 0.86、0.76、0.66、0.56、0.46、0.36、0.26 s。令 $T$ 为这条回合的决策总数，故 $T=1$ 或 $8$。

用 $O_t,A_t,R_{t+1}$ 表示观测、动作和动作之后得到的奖励，小写 $o_t,a_t,r_{t+1}$ 表示一次采样的具体取值。观测只含决策时可用的特征。令 $\theta$ 为策略网络参数，$\phi$ 为价值网络参数，$\pi_\theta(a\mid o)$ 表示给定观测选动作的概率，$V_\phi(o)$ 估计从此刻起的回报。

| 决策 | Actor 输入与输出 | Critic 输入与输出 |
|---|---|---|
| 选时 | 对 7 个候选分别用同一个 10 → 48 → 48 → 1 网络评分 | 展平 7 × 10 个特征，70 → 48 → 48 → 1 |
| 横移 | 14 → 48 → 48 → 7，输出七档增量的分数 | 14 → 48 → 48 → 1 |

每个 Actor 输出的七个分数记为 $\ell_1,\ldots,\ell_7$，用 $\pi_\theta(i\mid o)=\exp(\ell_i)/\sum_{j=1}^7\exp(\ell_j)$ 转为概率。训练时抽样，评测时取最大分数。两个决策各有一套独立参数，**训练共四个网络，部署只导出两个 Actor**。[特征计算](../src/rl_policy.py)和[训练代码](../src/train_ppo.py)使用相同的动作顺序。

## 5.2　一次穿门的奖励如何分给不同决策

令 $\Delta$ 为选时偏移，单位秒。横移第 $t$ 步剩余时间为 $\tau_t$，实际执行增量为 $d_t$，单位米。定义最大增量 $b_t=\min(0.24,2\tau_t^3)$。令 $m$ 为第二章所述的最小余量在训练环境中的估计，即在 19 个采样点上对理想跟踪轨迹评分。指示函数 $\mathbf1\{\cdot\}$ 在条件成立时取 1，否则取 0。

[训练环境](../src/rl_env.py)规定三部分得分。选时和横移要付出代价，直到最后一步才加入穿门结果。

$$
\begin{aligned}
r_{\rm time} &=-4(0.10|\Delta|+0.07\,\mathbf1\{\Delta=0.6\}),\\
r_{{\rm move},t}&=-0.10|d_t|-0.04(d_t/b_t)^2,\\
r_{\rm end}&=4m-3\max(0.15-m,0)-\mathbf1\{m<0\}.
\end{aligned}
$$

取 $\gamma=1$，定义终点之后 $G_T=0$，有 $G_t=R_{t+1}+G_{t+1}$。逐次代入到终点，

$$
G_0=R_1+R_2+\cdots+R_T
=r_{\rm time}+\sum_{t=1}^{T-1}r_{{\rm move},t}+r_{\rm end}.
$$

若 $T=1$，求和为空，第一步便同时获得选时得分和最终得分。若 $T=8$，选时会影响后七步的观测和结果，因此必须把后续回报传回选时网络。真实门轨迹用于环境评分，不能作为 Actor 的未来输入。

## 5.3　从期望回报到可采样的梯度

令 $\xi$ 表示一条包含场景、观测、动作和奖励的完整轨迹。$p_\theta(\xi)$ 为其概率或密度，$G_0(\xi)$ 为这条已确定轨迹的回报。以下用求和表示，连续变量相应改为积分。对固定轨迹，奖励规则不显式依赖参数。利用 $\nabla p=p\nabla\log p$，

$$
\begin{aligned}
J(\theta)&=\sum_\xi p_\theta(\xi)G_0(\xi),\\
\nabla_\theta J(\theta)&=\sum_\xi G_0(\xi)\nabla_\theta p_\theta(\xi)\\
&=\sum_\xi p_\theta(\xi)G_0(\xi)\nabla_\theta\log p_\theta(\xi).
\end{aligned}
$$

初始场景和环境转移在给定动作后不含策略参数。把轨迹概率的各因子取对数，求导只剩每次选动作的项。这里 $\theta$ 包含两套策略参数，每一步只使用对应网络。

$$
\nabla_\theta\log p_\theta(\xi)
=\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t\mid o_t).
$$

在抽取当前动作之前，令 $\mathcal H_t$ 表示已知的历史与当前观测。在给定这些信息时，对七个动作平均，

$$
\begin{aligned}
&\mathbb E[\nabla_\theta\log\pi_\theta(A_t\mid O_t)\mid\mathcal H_t]\\
&=\sum_a\pi_\theta(a\mid O_t)\nabla_\theta\log\pi_\theta(a\mid O_t)\\
&=\nabla_\theta\sum_a\pi_\theta(a\mid O_t)=\nabla_\theta 1=0.
\end{aligned}
$$

所以上式乘以抽动作前已知的量，条件期望仍为零。第一次用它去掉过去奖励 $\sum_{k=0}^{t-1}R_{k+1}$，使 $G_0$ 变成 $G_t$。第二次用它减去状态基线 $V_\phi(O_t)$。二者分别满足同一条件，数值无需相等。得到

$$
\boxed{\nabla_\theta J(\theta)=
\mathbb E_{\pi_\theta}\left[
\sum_{t=0}^{T-1}
\nabla_\theta\log\pi_\theta(A_t\mid O_t)
\big(G_t-V_\phi(O_t)\big)\right].}
$$

给定一条样本，回报是一次实际结果。减去基线得到的是优势的样本估计。训练时再用下面的多步估计代替它，可能引入价值估计误差。

## 5.4　由一步预测误差推到两套网络的 GAE

令 $\bar V_t$ 为采样时对应 Critic 的输出，$\bar V_T=0$。走一步后，可以用 $R_{t+1}+\bar V_{t+1}$ 估计未来总回报。减去出发前的估值，得到一步时序差分误差 $\delta_t$。再把下一步的误差加进来，

$$
\begin{aligned}
\delta_t&=R_{t+1}+\bar V_{t+1}-\bar V_t,\\
\delta_t+\delta_{t+1}
&=R_{t+1}+\bar V_{t+1}-\bar V_t
+R_{t+2}+\bar V_{t+2}-\bar V_{t+1}\\
&=R_{t+1}+R_{t+2}+\bar V_{t+2}-\bar V_t.
\end{aligned}
$$

令 $K=T-t$。取 $n$ 步的优势估计 $\hat A_t^{(n)}=\sum_{j=0}^{n-1}\delta_{t+j}$。对 $n<K$ 取权重 $(1-\lambda)\lambda^{n-1}$，最后一步取剩余权重 $\lambda^{K-1}$，总和为 1。误差 $\delta_{t+j}$ 从第 $j+1$ 步开始出现，合计权重为

$$
\sum_{n=j+1}^{K-1}(1-\lambda)\lambda^{n-1}+\lambda^{K-1}
=\lambda^j-\lambda^{K-1}+\lambda^{K-1}=\lambda^j.
$$

所以取 $\lambda=0.95$，从末尾向前递推就能复用下一项的结果。

$$
\boxed{\hat A_T=0,\qquad
\hat A_t=\sum_{j=0}^{K-1}\lambda^j\delta_{t+j}
=\delta_t+0.95\hat A_{t+1}.}
$$

[rollout](../src/train_ppo.py)先倒序算七次横移，再处理第一次选时。对有横移的回合，选时优势为 $R_1-\bar V_0+\bar V_1+0.95\hat A_1$。其中 $\bar V_0$ 来自选时 Critic，$\bar V_1$ 来自横移 Critic。若第一步已经结束，后两项均为零。

每项多步估计都减过一次 $\bar V_t$。加权后基线总系数仍为 $-1$。加回它得到 Critic 的训练目标 $y_t=\bar V_t+\hat A_t$。**先构造价值目标，再按各自批次标准化 Actor 的优势**，记标准化结果为 $\tilde A_t$。

## 5.5　为什么要同时用概率比、裁剪和最小值

保存旧策略参数 $\theta_{\rm old}$ 采样时的动作对数概率。对同一观测和已记录动作，候选参数 $\theta$ 重新计算概率。定义

$$
\rho_t(\theta)=
\frac{\pi_\theta(a_t\mid o_t)}{\pi_{\theta_{\rm old}}(a_t\mid o_t)}
=\exp\big(\log\pi_\theta(a_t\mid o_t)-\log\pi_{\theta_{\rm old}}(a_t\mid o_t)\big).
$$

旧概率在分母固定。求导得 $\nabla_\theta\rho_t=\rho_t\nabla_\theta\log\pi_\theta(a_t\mid o_t)$。在采样参数处 $\rho_t=1$，故 $\rho_t\tilde A_t$ 的梯度就是该样本的加权对数概率梯度。比率只校正给定观测下的动作概率，没有校正新策略导致的整条轨迹分布变化。这是局部代理目标。

将 $\rho$ 限制在 $[0.8,1.2]$ 内得到 $c(\rho)=\min(\max(\rho,0.8),1.2)$。每个样本最大化的目标为

$$
\begin{aligned}
L_t&=\min(\rho_t\tilde A_t,c(\rho_t)\tilde A_t)\\
&=\begin{cases}
\tilde A_t\min(\rho_t,1.2),&\tilde A_t\ge0,\\
\tilde A_t\max(\rho_t,0.8),&\tilde A_t<0.
\end{cases}
\end{aligned}
$$

负数乘法会翻转大小关系，所以第二种情况出现最大值。正优势动作被过度降概率时，原始项更小，仍保留让概率回升的梯度。若只保留裁剪项，低于 0.8 时该方向的梯度也会消失。裁剪限制单个样本继续获益的方向，无法保证更新后所有概率比都在区间内。

<details>
<summary>手算　相同的概率比为什么在两种优势下表现不同</summary>

取旧概率 0.4、新概率 0.2，得到 $\rho=0.5$，裁剪后为 0.8。若 $\tilde A=2$，两项为 1 和 1.6，取 1，仍随概率比变化。若 $\tilde A=-2$，两项为 −1 和 −1.6，取 −1.6，继续降低该动作概率不再增加这项收益。

</details>

## 5.6　训练实际最小化的量

令 $\mathcal B$ 为一次小批量的样本索引集合，$H_t=-\sum_a\pi_\theta(a\mid o_t)\log\pi_\theta(a\mid o_t)$ 为策略熵，$\beta$ 为熵权重。将要最大化的策略目标取负，加上价值误差与鼓励探索的熵项，

$$
\boxed{\mathcal L=\frac1{|\mathcal B|}\sum_{t\in\mathcal B}
\left[-L_t+\frac12(V_\phi(o_t)-y_t)^2-\beta H_t\right].}
$$

[optimize](../src/train_ppo.py) 每轮抽取 512 个场景，采集新动作与旧对数概率。两类样本分别打乱并划分为最多 512 条的小批量，重复 4 轮。训练时梯度范数上限为 1，使用 Adam 更新。旧对数概率、优势和价值目标在这四轮内保持固定。

**评测边界**　[训练记录](../src/ppo_results/learning.csv)中的验证余量取自快速环境。[追加闭环实验](../src/ppo_results/random_check.csv)中两种方法的选时全部相同，平均最小余量增加 2.80 cm 的差异来自横向修正。不能据此声称选时策略也带来了相同的收益。

---

[项目首页](../README.md) · [状态估计](01-estimation.md) · [轨迹规划](02-planning.md) · [刚体动力学](03-dynamics.md) · [NMPC](04-nmpc.md) · **PPO**
