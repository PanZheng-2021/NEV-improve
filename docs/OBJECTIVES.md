# v1.0分裂目标的精确定义

权威实现：`src/train_components.py`的`FastPSTree.candidates`与`_grow`；`raw_objectives`是便于逐项核对的参考计算。这里记录当前实现，下一版可以针对汽车问题重新设计。

## 分支、输入与记号

- 对候选“字段f等于取值v”，A为等于分支，B为不等于分支；代码中A最终为`right`，B为`left`。
- `nA+nB=n`；`y`为0/1销量高低标签。
- `pA`、`pB`为分支标签均值，先保留两位小数。
- 取f关联的k个情感方面；各方面分支均值`mA[j]`、`mB[j]`也先保留两位小数。
- 所有字段均按名义类别处理，不按C/N代号的数值大小分裂。

## 七项原始量（按当前计算顺序）

```text
gini = round(200 * [1 - {nA*(pA^2+(1-pA)^2)
                         + nB*(pB^2+(1-pB)^2)}/n])

invar = round(100 * mean_B[(y-pB)^2])

outvar = round(100 * nA*nB*(pA-pB)^2 / (n/2)^2)

prc = max over label c in {0,1}:
      round(100 * count_B(y=c)/count_parent(y=c))

outsent = round(100 * nA*nB/k * sum_j[(mA[j]-mB[j])^2] / (n/2)^2)

insent = round(100 * sum_B,j[(s[j]-mB[j])^2] / (nB*k*k))

prcsent = max over sentiment bin c in {negative,neutral,positive}:
          sum_j round(100/k * count_B(bin(s[j])=c)
                             /count_parent(bin(s[j])=c))
```

- 父节点某类别计数为0时，跳过对应比例项。
- 情感分区：`s < -0.33`为负面；`-0.33 <= s < 0.33`为中性；`s >= 0.33`为正面。
- `prc`、`prcsent`是针对B侧的类别保留量，不应改称B侧纯度，也不等于叶子的预测准确率。
- `insent`分母中的`k*k`、各处舍入顺序均保留当前实现，不能在声称精确复现时自行“修正”成其他方差公式。它们是否适合汽车问题正是下一阶段可讨论的内容。

## 节点内归一化与加权

对同一节点所有合法候选的第j项目标，令`low=min(raw)`、`high=max(1,max(raw))`：

```text
若 high == low：scaled = raw / (high/100)
否则：           scaled = (raw-low+1) / ((high-low)/100)
最后 scaled 转成整数（截断小数部分）

score = scaled · (weights * [-1,-1,+1,+1,+1,-1,+1])
```

由于存在`+1`与整数截断，不能把这个过程描述成普通的严格0—100线性缩放。当前权重为`[0,0,0,40,100,20,100]`，因此仅`prc/outsent/insent/prcsent`四项直接影响选择。分数相同时沿用候选遍历次序中的第一个最大值。

每个节点最多随机选11个具有合法分裂的属性；每个候选左右两侧至少20个结构样本。`min_fraction=0.0`，没有额外比例限制。

## 参数来源与后续改动边界

- 权重来自前序价格分层模型的50次TPE试验、车系分组5折F0.2选择；最优记录存于`historical_tuning.json`。
- 该历史最佳记录中的深度4、最小叶样本40不能代替当前配置；本版以`configs/v1.json`为准，最小叶样本实际为20、深度8。
- 本版完整重训只重建当前已确认结构，不重新执行历史TPE搜索。
- 改目标时应同时检查目标方向、量纲、归一化、情感方面数k的影响、B侧偏好、同义编码、最小样本限制和候选数量。保留旧基线，另写新配置及结果。
