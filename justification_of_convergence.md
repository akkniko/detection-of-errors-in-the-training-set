## Почему гистограммы энтропии clean/noisy сходятся при увеличении температуры

В этой части рассматривается **обычная энтропия без знака**, рассчитанная для Softmax от логитов. Для объекта $i$ и эпохи $e$:

$$
p_{i,e,k}(T)=\frac{\exp(z_{i,e,k}/T)}{\sum_{j=1}^{K}\exp(z_{i,e,j}/T)},
\qquad
H_{i,e}(T)=-\sum_{k=1}^{K}p_{i,e,k}(T)\ln p_{i,e,k}(T).
$$

В коде для каждого объекта берётся средняя энтропия по всем $E$ эпохам:

$$
\overline H_i(T)=\frac{1}{E}\sum_{e=1}^{E}H_{i,e}(T).
$$

### 1. Предел Softmax при $T\to\infty$

Обозначим среднее значение логитов объекта на конкретной эпохе через $\bar z=\frac{1}{K}\sum_{k=1}^{K}z_k$, а центрированные логиты через $a_k=z_k-\bar z$. Тогда $\sum_k a_k=0$. Вычитание одного и того же числа из всех логитов не меняет Softmax, поэтому:

$$
p_k(T)=\frac{\exp(a_k/T)}{\sum_j\exp(a_j/T)}.
$$

При большой температуре $a_k/T\to0$, и по разложению экспоненты:

$$
\exp(a_k/T)=1+\frac{a_k}{T}+O(T^{-2}).
$$

Следовательно, числитель стремится к $1$, а знаменатель — к $K$:

$$
\boxed{\lim_{T\to\infty}p_k(T)=\frac{1}{K}}.
$$

То есть Softmax становится равномерным для **каждого объекта**, независимо от его исходных логитов и от того, была ли его метка испорчена.

### 2. Предел энтропии

Подставим равномерное распределение в формулу энтропии:

$$
\lim_{T\to\infty}H(T)
=-\sum_{k=1}^{K}\frac{1}{K}\ln\frac{1}{K}
=\ln K.
$$

В эксперименте $K = 10$, поэтому:

$$
\boxed{H(T)\longrightarrow\ln 10\approx2.302585.}
$$

Важно, что предел один и тот же для каждого объекта. Поэтому после усреднения по эпохам также выполняется

$$
\boxed{\lim_{T\to\infty}\overline H_i(T)=\ln K\quad\text{для любого } i.}
$$

### 3. Почему разброс значений исчезает

Это можно увидеть не только из предела, но и из асимптотического разложения. Для фиксированного набора логитов:

$$
H(T)=\ln K-\frac{1}{2KT^2}\sum_{k=1}^{K}(z_k-\bar z)^2+O(T^{-3}).
$$

Таким образом, отличие энтропии отдельного объекта от $\ln K$ убывает примерно как $1/T^2$. Для двух групп — clean и noisy — средние различаются на величину порядка $1/T^2$, а стандартное отклонение значений внутри каждой группы также стремится к нулю.

В терминах распределений обе группы стремятся к одной и той же точечной массе:

$$
\boxed{\mathcal D(\overline H\mid \text{clean}),\;
\mathcal D(\overline H\mid \text{noisy})
\;\longrightarrow\;\delta_{\ln K}.}
$$

Именно поэтому две гистограммы с ростом $T$ сжимаются около одного значения $\ln K$. Это не означает, что исходные объекты стали похожи: температуру искусственно увеличили, и Softmax перестал отражать различия между логитами.

### 4. Числа из сохранённого запуска

Для текущего запуска FashionMNIST (`VAL_LIMIT = 3000`, из них 2700 clean и 300 noisy) сохранены следующие значения:

| Показатель | $T = 1$ | $T = 2048$ |
|---|---:|---:|
| Средняя энтропия clean | 0.7138126 | 2.3025847673 |
| Средняя энтропия noisy | 0.7254515 | 2.3025847597 |
| Std clean | 0.3425 | $9.016\cdot10^{-8}$ |
| Std noisy | 0.3403 | $9.525\cdot10^{-8}$ |
| KS $D$ | 0.068889 | 0.064074 |

При $T = 2048$ обе средние практически равны $\ln 10$, а стандартные отклонения стали порядка $10^{-7}$. Это и есть численное подтверждение схождения гистограмм.

**Оговорка про KS $D$.** KS $D$ — максимальная вертикальная разность эмпирических функций распределения, а не расстояние между средними или ширина гистограмм. Поэтому при очень узких распределениях KS $D$ не обязана уменьшаться пропорционально их ширине: малые остаточные различия и порядок значений могут сохранять ненулевое $D$. В данном запуске $D$ изменилось с $0.068889$ до $0.064074$, хотя значения энтропии почти сжались в одну точку. Поэтому для объяснения схождения здесь нужно смотреть прежде всего на средние и стандартные отклонения вместе с гистограммами, а KS $D$ трактовать отдельно.

---

## Signed Entropy по эпохам: влияние температуры

Для связи с исходной идеей SEI дополнительно строятся траектории знаковой энтропии отдельных объектов. В отличие от предыдущих гистограмм здесь рассматривается **каждая эпоха отдельно**, а не средняя энтропия объекта по эпохам.

$$
SE_{i,e}(T)=
\begin{cases}
+H_{i,e}(T), & \arg\max_k z_{i,e,k}=y_i,\\
-H_{i,e}(T), & \arg\max_k z_{i,e,k}\ne y_i.
\end{cases}
$$

Для отображения в диапазоне $[-1, 1]$ график использует нормировку $SE/\ln K$. Это только масштаб оси: исходный расчёт SEI в ноутбуке остаётся суммой ненормированной знаковой энтропии по эпохам.

Для любой положительной температуры:

$$
\arg\max_k\frac{z_k}{T}=\arg\max_k z_k.
$$

Следовательно, **знак Signed Entropy при изменении температуры не меняется**. Меняется только модуль: при $T\to\infty$ энтропия стремится к $\ln K$, а нормированная знаковая энтропия — к $+1$, если предсказание совпадает с наблюдаемой меткой, и к $-1$, если не совпадает.

На графиках выбираются три характерные траектории: согласие на протяжении обучения, переход от несогласия к согласию и несогласие на протяжении обучения. Площадь между кривой и нулём визуально отражает вклад эпох в сумму Signed Entropy, используемую SEI.




# Signed Entropy trajectories: три характерных объекта для трёх температур.
# Используются те же validation-логиты и noisy labels, что и в диагностике гистограмм.
logits_trajectory = np.asarray(diagnostic_val_logits, dtype=np.float64)
observed_labels = np.asarray(diagnostic_y_val_noisy, dtype=int)
noise_mask = np.asarray(diagnostic_val_noise_mask, dtype=bool)
predicted_labels = np.argmax(logits_trajectory, axis=-1)
agreement = predicted_labels == observed_labels[None, :]
num_epochs, num_samples, num_classes_local = logits_trajectory.shape
log_num_classes = float(np.log(num_classes_local))

if num_epochs < 2 or num_samples < 3:
    raise ValueError("Для графиков Signed Entropy нужно минимум 2 эпохи и 3 объекта")

agreement_rate = agreement.mean(axis=0)
quarter = max(1, num_epochs // 4)
early_agreement = agreement[:quarter].mean(axis=0)
late_agreement = agreement[-quarter:].mean(axis=0)
transition_score = late_agreement - early_agreement
used_indices = set()


def choose_example(candidates, score, maximize=True):
    """Выбирает ещё не использованный объект с максимальным/минимальным score."""
    candidates = np.asarray(candidates, dtype=int)
    candidates = np.asarray([idx for idx in candidates if idx not in used_indices], dtype=int)
    if candidates.size == 0:
        candidates = np.asarray(
            [idx for idx in range(num_samples) if idx not in used_indices], dtype=int
        )
    if candidates.size == 0:
        raise RuntimeError("Не удалось выбрать три различных объекта для графиков")
    local = score[candidates]
    selected = int(candidates[np.argmax(local) if maximize else np.argmin(local)])
    used_indices.add(selected)
    return selected


# 1) Модель обычно согласна с наблюдаемой меткой: предпочтительно clean.
clean_ids = np.flatnonzero(~noise_mask)
stable_match_ids = clean_ids[agreement_rate[clean_ids] >= 0.95]
if stable_match_ids.size == 0:
    stable_match_ids = clean_ids if clean_ids.size else np.arange(num_samples)
idx_stable_match = choose_example(stable_match_ids, agreement_rate, maximize=True)

# 2) В начале модель не согласна с меткой, а к концу начинает соглашаться.
transition_ids = np.flatnonzero(
    (early_agreement <= 0.50) & (late_agreement >= 0.50) & (transition_score > 0)
)
idx_transition = choose_example(transition_ids, transition_score, maximize=True)

# 3) Модель преимущественно не согласна с наблюдаемой меткой: предпочтительно noisy.
noisy_ids = np.flatnonzero(noise_mask)
stable_mismatch_ids = noisy_ids[agreement_rate[noisy_ids] <= 0.05]
if stable_mismatch_ids.size == 0:
    stable_mismatch_ids = noisy_ids if noisy_ids.size else np.arange(num_samples)
idx_stable_mismatch = choose_example(stable_mismatch_ids, agreement_rate, maximize=False)

example_specs = [
    ("Agreement throughout", idx_stable_match),
    ("Transition: disagreement to agreement", idx_transition),
    ("Disagreement throughout", idx_stable_mismatch),
]

# T=1, выбранная по Validation AP температура и верхняя граница сетки.
# Если значения совпали, дубликат не строится.
signed_temperature_cases = []
for temperature, suffix, display_name in [
    (1.0, "T1", "T = 1"),
    (float(best_logit_temperature), "Tbest", f"T best = {best_logit_temperature:g}"),
    (float(max(TEMPERATURE_GRID)), "Tmax", f"T max = {max(TEMPERATURE_GRID):g}"),
]:
    if not any(np.isclose(temperature, existing[0]) for existing in signed_temperature_cases):
        signed_temperature_cases.append((temperature, suffix, display_name))


def normalized_signed_entropy_for_sample(sample_idx, temperature):
    """Signed Entropy по эпохам, нормированная на ln(K) только для масштаба графика."""
    z = logits_trajectory[:, sample_idx, :] / float(temperature)
    z = z - np.max(z, axis=-1, keepdims=True)
    exp_z = np.exp(z)
    probabilities = exp_z / np.sum(exp_z, axis=-1, keepdims=True)
    probabilities = np.clip(probabilities, np.finfo(np.float64).tiny, 1.0)
    entropy_values = -np.sum(probabilities * np.log(probabilities), axis=-1)

    # Знак берём по исходным логитам: деление на положительную T argmax не меняет.
    sign = np.where(predicted_labels[:, sample_idx] == observed_labels[sample_idx], 1.0, -1.0)
    return sign * entropy_values / log_num_classes


for temperature, suffix, display_name in signed_temperature_cases:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharex=True, sharey=True)
    for ax, (pattern_name, sample_idx) in zip(axes, example_specs):
        curve = normalized_signed_entropy_for_sample(sample_idx, temperature)
        epochs = np.arange(1, num_epochs + 1)
        label_status = "noisy" if noise_mask[sample_idx] else "clean"
        observed_class = int(observed_labels[sample_idx])
        final_prediction = int(predicted_labels[-1, sample_idx])
        agreement_fraction = float(agreement_rate[sample_idx])

        ax.fill_between(
            epochs, 0.0, curve, where=(curve >= 0),
            color="seagreen", alpha=0.28, interpolate=True,
        )
        ax.fill_between(
            epochs, 0.0, curve, where=(curve < 0),
            color="indianred", alpha=0.28, interpolate=True,
        )
        ax.plot(epochs, curve, color="black", linewidth=1.6)
        ax.axhline(0.0, color="black", linewidth=0.9)
        ax.set_title(
            f"{pattern_name}\nidx={sample_idx}, {label_status}, "
            f"y={observed_class}, final pred={final_prediction}, "
            f"agree={agreement_fraction:.2f}",
            fontsize=9,
        )
        ax.set_xlabel("Epoch")
        ax.set_ylim(-1.05, 1.05)
        ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        ax.grid(alpha=0.18)

    axes[0].set_ylabel("Normalized Signed Entropy / ln(K)")
    fig.suptitle(
        f"{DATASET_NAME}: Signed Entropy trajectories, {display_name}",
        y=1.04, fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, f"signed_entropy_examples_{suffix}.png"),
                dpi=220, bbox_inches="tight")
    plt.show()
    plt.close(fig)

# Сохраняем информацию о выбранных примерах, чтобы их можно было однозначно восстановить.
selected_examples_df = pd.DataFrame([
    {
        "pattern": pattern_name,
        "sample_index": int(sample_idx),
        "label_status": "noisy" if noise_mask[sample_idx] else "clean",
        "observed_label": int(observed_labels[sample_idx]),
        "final_prediction": int(predicted_labels[-1, sample_idx]),
        "agreement_fraction": float(agreement_rate[sample_idx]),
        "early_agreement_fraction": float(early_agreement[sample_idx]),
        "late_agreement_fraction": float(late_agreement[sample_idx]),
    }
    for pattern_name, sample_idx in example_specs
])
display(selected_examples_df)
selected_examples_df.to_csv(
    os.path.join(OUTPUT_DIR, "signed_entropy_example_samples.csv"), index=False
)





# **Теория (формулы) logits, features и вычисление в SEI-research**

## 1) логиты, признаки

**features** - промежуточное представление изображения после `fc1` и ReLU, его размерность: 64

$${h_e(x) = \operatorname{ReLU}(W_1^{(e)}q_e(x)+b_1^{(e)})}$$
где $q_e$ : 
$$q_e(x) = \operatorname{Flatten}(\operatorname{Conv}_{\theta_e}(x))$$

Последний полносвязный слой формирует:

$${z_e(x) = W_2^{(e)}h_e(x)+b_2^{(e)}}$$

Это **logits** - вектор из $K$ необработанных оценок классов после `fc2`, до Softmax, $K=10$

$e$ - эпоха обучения, для каждого изображения сохраняются `features` и `logits` после каждой эпохи.

---

## 2) Softmax от logits

$$P_{i,c}^{(e)} = \operatorname{Softmax}(z_i^{(e)})_c = \frac{\exp(z_{i,c}^{(e)})}{\sum_{j=1}^{K}\exp(z_{i,j}^{(e)})}$$

Здесь нет прототипов, а параметр `tau` = 1.
Затем по $P$ вычисляется SEI по формулам ниже.

**пунктирная линия 0.7 на графике AUPRC:** при `seed=42` и симметричном шуме 20% на валидации получено `AUPRC = 0.697` - результат контрольного варианта `SEI (softmax logits)`, измеренный на валидации. Линия - горизонтальный baseline для сравнения с прототипными вариантами


## 3. Прототипы для features или logits

В обоих вариантах отличается только $v_i^{(e)}$:

* для `features`: $v_i^{(e)} = h_e(x_i)$;
* для `logits`: $v_i^{(e)} = z_e(x_i)$.

Для каждого класса $c$ на каждой эпохе вычисляется средний вектор по изображениям, которым в используемой разметке присвоен этот класс:

$${\mu_c^{(e)} = \frac{1}{n_c}\sum_{i:y_i=c}v_i^{(e)}}$$

Здесь $y_i$ - текущая метка обучающего изображения, а $n_c$ - число изображений с этой меткой

Перед сравнением векторы нормируются:

$$\widehat v_i^{(e)} = \frac{v_i^{(e)}}{\Vert{}v_i^{(e)}\Vert{}_2+\varepsilon}, \qquad \widehat\mu_c^{(e)} = \frac{\mu_c^{(e)}}{\Vert{}\mu_c^{(e)}\Vert{}_2+\varepsilon}$$
Здесь эпсилон используются для избежания деления на 0

Косинусное сходство изображения с каждым прототипом:

$${s_{i,c}^{(e)} = \widehat v_i^{(e)}\cdot\widehat\mu_c^{(e)}}$$

Сходства превращаются в вероятности Softmax с параметром $\tau$:

$${P_{i,c}^{(e)} = \frac{\exp(s_{i,c}^{(e)}/\tau)}{\sum_{j=1}^{K}\exp(s_{i,j}^{(e)}/\tau)}}$$


---

## 4) Энтропия

Энтропия распределения вероятностей изображения на эпохе $e$:

$${H_i^{(e)} = -\sum_{c=1}^{K}P_{i,c}^{(e)}\ln(P_{i,c}^{(e)}+\varepsilon)}$$



$$SE_i^{(e)} = \begin{cases} +H_i^{(e)}, & \arg\max_c P_{i,c}^{(e)} = y_i, \\ -H_i^{(e)}, & \arg\max_c P_{i,c}^{(e)} \neq y_i. \end{cases}$$


$${SEI_i = \sum_{e=1}^{E}SE_i^{(e)}}$$

рейтинг подозрительности имеет противоположный знак:

$${\operatorname{Score}_i = -SEI_i}$$

Поэтому большие значения `Score` означают более подозрительную метку

---

## 5) Другие варианты

* **SEI (softmax logits):** обычный Softmax от logits без прототипов; знаковая энтропия суммируется по всем эпохам
* **SEI прототипы [logits]:** прототипы строятся в пространстве logits, затем косинусное сходство, Softmax с $\tau$ и SEI
* **SEI прототипы [features]:** то же самое, но прототипы строятся в пространстве features
* **SE@last:** используется знаковая энтропия только последней эпохи.
* **SE@middle:** используется знаковая энтропия средней эпохи
* **EI без знака:** суммируется обычная энтропия без проверки совпадения предсказания с меткой.
