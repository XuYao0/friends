# 基于智能体记忆的长期对话中情感识别的研究
一、国内外研究综述

1.选题与任务定义

本选题隶属于情感计算（Affective Computing）这一跨学科领域。

情感计算任务大致可以分为两大主流分支：情感识别和情感生成。情感识别任务的目标是给定文本、语音、面部图片等模态信息，给出这些信息蕴含的情感。情感生成任务的目标是创建能够引发人类情感反应的内容，比如富含同理心的对话生成（常应用于情感陪伴和心理治疗）。

自1995年R.W. Picard系统性提出“情感计算”以来[1]，如何使计算机理解人类情感（即情感识别任务）一直是核心研究方向。情感识别的任务可以分为若干子任务，包括情感分析（Sentiment Analysis, SA）、对话中的情感识别（Emotion Recognition in Conversation, ERC）、讽刺检测（Sarcasm Detection, SD）等任务。SA是情绪识别的核心，专注于自动识别和分类用户内容中表达的情感，用户内容包括但不限于网络评论等。ERC属于对话级别的情感理解，旨在预测对话中每条话语的情感标签。SD专注于用户内容中的隐式情感线索。随着LLM带来的自然语言处理能力的提升，这些任务相互之间的泛化成为可能，从而逐渐被统一起来。本研究将主要关注ERC任务，具体来说是其在长期对话中的变体。

2.情感模型

一般来说情感识别任务中的情感模型主要有以下三种：①极性情感，将情感分为消极、中性、积极三类；②细粒度分类情感，将情感分为高兴、悲伤、惊讶等类别，常见的有六到七种，更细粒度的还有二十余种，等等；③VAD情感，将情感分为三个维度来表达，分别是V（Valence，效价，表示情感的正负性，即快乐、满足或是悲伤、愤怒等状态）、A（Arousal，唤醒度，表示情感的激活或兴奋程度，即激动、紧张或是放松、困倦等状态）、D（Dominance，支配度，表示个体对情境的控制程度，即自信、果断或是恐惧、无助等状态），三个维度都可以用连续的数字来表示，从而将情感建模于一个三维空间。

3.benchmark

ERC任务常用的benchmark包括但不限于以下几种：

（1）MELD[2]

MELD是一个多模态、多方对话的情感识别数据集。数据来源于美剧《老友记》的对白，包括文本、音频、视觉三种模态的信息。对话类型是多方对话，即对话中通常有多个参与者。数据规模包含1433次对话，总计13708条话语。MELD为每条话语标注了以下七种情感之一：愤怒、厌恶、悲伤、快乐、中性、惊讶和恐惧。MELD还为每条话语标注了极性情感。评估指标包括分类准确率和加权后的F1分数。

（2）EmoryNLP[3]

EmoryNLP是一个文本模态的情感识别数据集。数据同样来源于美剧《老友记》的对白。数据类型是单条话语，数据只包含说话者的姓名和所说的一句话，以及对应的情绪。数据规模包括12606条话语。EmoryNLP为每条话语标注了以下七种情感之一：悲伤、生气、害怕、强大（powerful）、平静、快乐、中性。EmoryNLP还通过将这七种情绪映射到极性情感来完成极性情感的标注。评估指标包括针对7个情感类别的分类准确率和3个情感极性的分类准确率，以及F1分数。

（3）IEMOCAP[4]

IEMOCAP是一个多模态情感识别数据集。数据来源于由十位专业表演者在精心设计的场景下进行即兴或剧本式的对话表演，包括文本、音频、视频多种模态的信息。对话类型以双人对话为主。数据规模包含超过10000条话语。IEMOCAP为每条话语标注了以下九种情感之一：愤怒、高兴、兴奋、悲伤、沮丧、害怕、惊讶、其他、中性。IEMOCAP还提供了VAD情绪模型的连续标注值。评估指标包括对离散情感标签分类的加权准确率，以及非加权准确率。

（4）DailyDialog[5]

DailyDialog是一个文本模态的情感识别数据集。数据来源于多个旨在帮助英语学习者练习日常对话的网站。数据规模包含13118次对话，总体积102986条话语。对话类型是双人对话。DailyDialog为每条话语标注了以下八种情感之一：愤怒、厌恶、恐惧、快乐、悲伤、惊讶、其他、中性。评估指标包括分类准确率和加权F1分数。

4.预训练语言模型（Pretrained language model，PLM）的相关表现

在transformer架构被提出以后，BERT系列模型被广泛应用于上下文理解和分类任务，情感识别也是其一。然后研究者们开始尝试将BERT系列模型与GNN等神经网络结合，或者加入更多的相关信息，以期提高模型在情感分类方面的能力。

Xingle Xu等人收集了对话者的个性信息（对话信息来自电视剧本）[6]，基于COMET模型与CICERO模型为每条对话生成相关的常识信息和情感信息，用这些信息来丰富输入，最后将这些信息与话语输入RoBERTa-large，进行情感分类。Bo Xu等人构建了一个图Transformer网络[7]，建模了话语、说话人、情感触发事件之间的关系， 并将这GTN网络的输出与RoBERTa-Large模型和提取的话语特征进行拼接，最后将其接入到分类头。Yan Wang等人基于大五人格模型（将人格分为五个主要特质，用0或1的二分来代替该模型更常用的连续分数）[8]，使用基于BERT训练的人格识别模块，从对话得到人格信息，然后用预定义规则映射到自然语言描述。最后使用SimCSE模型提取特征，将对话历史作为过去特征，当前话语和当前人格作为查询特征，将未来的对话作为未来特征，三者拼接后送到分类器预测情感。

此外，还有些研究者利用PLM的掩码语言预测能力，通过加入一定的提示词，将情感分类任务转化为掩码词预测。这一模式在细粒度情感识别上的表现远弱于情感极性预测，并且表现出对部分细粒度情感类别的强烈偏好[9]。

5.大型语言模型（large language model，LLM）的相关表现

当LLM展现出强大的自然语言处理能力之后，Wenxuan Zhang等人系统性地评估了LLM在情感识别方面的表现[10]，以gpt-3.5-turbo为代表的LLM在根据给定文本输出情绪分类的任务上展现出强大的零样本能力，并且在少样本设置下，使用少样本进行上下文学习的LLM始终超越了使用同样样本进行训练的PLMs，但是在旨在提取多个情感元素（观点词、情感极性）的任务上，LLM的表现逊色于PLMs，甚至部分参数量较小的开源LLM出现了无法完全遵循指令的情况。Zengzhi Wang等人的研究也给出了类似的结论[11]。

于是，引入了指令微调来使LLM适应特定任务。Shanglin Lei等人针对ERC任务精心设计了指令[12]，指令包括模型角色（如情感专家）、任务定义、对话历史、所需识别情感的目标话语、模型必须选择的有限标签范围、基于语义相似度搜索到的“话语-情感”示例。同时还定义了说话人身份预测和下一句话语情感状态预测这两个辅助任务，联合计算这些任务的损失，来对llama2进行Lora微调。结果在IEMOCAP、MELD和EmoryNLP三个benchmark上表现非常好，均超越了PLMs。Yazhou Zhang等人通过GPT-4生成视觉信息的文本描述[13]，将这些描述与对话历史结合加入到指令中，来对llama2进行Lora微调，证明来自其他模态的信息有助于模型在ERC任务上的能力提升。Zhiwei Liu等人在网络评论的情感分析数据集上[14]，使用10个不同的任务指令模板，强化了LLM的指令遵循和泛化能力。过去的研究多致力于解决单个情感子任务上。针对这一情况，有研究者发现，LLM的泛化能力还体现在可以通过单个子任务的学习强化在其他子任务上的能力。Guiyang Hou等人提出渐进式的情感推理benchmark[15]，将情感子任务所需的推理信息层次化，形成了“情感分析→对话情感识别→讽刺检测”的递进关系，发现训练后的模型在未经训练的情感子任务和数据集上，于少样本设置下表现良好，展现出良好的通用情感知识学习能力。

在端到端的情感识别以外，有研究者开始尝试让模型输出更多的信息，或者人为设定推理步骤，来增强模型输出的可信度和可解释性。Zebang Cheng等人构建了一个多模态数据集MERR[16]，其中不仅包含粗粒度的情感分类标注，而且包含四千多条细粒度的“情感分类+推理线索”标注，在此基础上训练LLM给出推理线索的能力。有研究者将思维链（Chain-of-Thought，CoT）引入情感识别任务。Jaewook Lee等人改造了MELD[17]，收集了角色的个性特征和说话风格，对比了原始提示词、添加个性特征、添加说话风格、使用思维链这四种方式的效果差异，最后发现相比于原始提示词，添加额外信息和使用思维链使得部分模型的能力略有改善，而其他模型则无显著差异或略有下降。Tenggan Zhang等人构建了一个包含思维链的情感支持对话数据集ESD-CoT[18]，包含约1700条经过自动生成和人工校正的对话，它模仿人类“识别-理解-调节”情绪的过程，为对话中的每一条话语都添加了思考过程。类似地，Zhaopei Huang等人构建了从情感化表达推断情感原因的思维链过程[19]。

此外，由于单个模型的输出有时无法接近最优结果，有研究者设计了情感识别的多LLM框架。Xiaofei Sun等人提出了一个双LLM协商框架[20]，由一个LLM作为生成器来进行情感分析任务，并由一个LLM作为判别器来评估生成器输出内容是否可信，两者迭代直到达成一致，最终在零样本情况下超越了经过训练的PLMs基线模型。Ciaran Regan等人将记忆模块引入情感分析[21]，每当输入一个故事中的新事件，就会基于重要性、相关性、时效性对记忆进行检索，然后将其输入LLM进行总结和抽象概括，形成一种特定于该事件的“规范”（Norm），再将这一规范和新事件输入LLM进行新事件的理解并提供描述，最后将这一描述输入LLM得到二十种情感的程度得分，并将这一新事件和对应的规范存入图数据库。

RLHF技术被更多地应用于情感生成任务，而很少出现于情感识别任务。有研究者将RL技术应用于ERC任务[22]，但并非基于LLM，而是基于图卷积网络等神经网络结构，并且在IEMOCAP和MELD两个benchmark上的表现也并非突出。

6.文本模态上ERC任务的挑战

目前，文本模态ERC任务面临的首要瓶颈是基于旧架构的基准数据集相对落后。MELD、EmoryNLP、IEMOCAP和DailyDialog等常见基准，通常提供说话者姓名、多轮对话和粗粒度的离散情感类型标注。这些数据集主要用于检验参数量较小的PLMs的能力。然而，这种基准已不适应LLM的发展趋势。一方面，LLM上下文窗口的扩展和Agent记忆模组的发展，使得模型能够接受更长、更丰富的对话历史和角色信息。另一方面，LLM在生成可解释性文本方面的优势，使得简单的粗粒度情感类型预测目标无法充分体现其潜力。

第二个挑战是LLM记忆能力尚有不足。最近的研究正着手构建更具挑战性的长期对话基准，例如LOCOMO数据集通过LLM Agent架构和人工校准生成[23]，对话长度平均达到300轮、9K Tokens；LongDialQA数据集从电视剧剧本构建长对话数据集[24]，并手动为每个场景分配日期信息。对这些长期对话数据集的评估结果显示，即使是集成了长上下文LLMs或RAG等策略，模型在理解冗长对话以及掌握对话中长程时间和因果关系方面的能力，仍然显著落后于人类表现。

二、选题的理论意义、实际意义和创新点

1.理论意义：

大语言模型时代下，ERC任务还缺乏一个在长期对话中进行情感识别的新基准。同时，如何让LLM的记忆模组能够捕捉并理解这种长期依赖中的情感变化与背后的因果关系，也是一个亟待解决的问题。

2.实际意义：

随着社会原子化趋势加剧，情感陪伴类AI的潜在需求非常庞大。本研究致力于评估与增强模型在长期交互中理解用户情感的能力，可以为相关产品强化理论基础。

3.创新点：

将ERC任务推广到长期对话情景，并构建新的相关基准。将情感识别与记忆模块相结合，探索LLM记忆模块捕捉并理解长期依赖中的情感变化的方式。

三、所要解决的主要问题及研究途径与方法

1.所要解决的主要问题

如何在长期对话中对情感“是什么”以及“为什么”进行统一建模。

如何使模型在超长对话历史中，能够有效召回并利用早期的关键信息来辅助当前的情感推理。

2.研究途径与方法

首先，构建长期对话情感识别基准数据集。以《老友记》等长剧本对话为基础，利用已有的标注（MELD/EmoryNLP）、LLM预标注结合人工校准的方式，扩展对话窗口至全剧集范围。基于OCC理论，对每一轮对话进行包括情感触发对象、认知评价描述、细粒度情感类别及强度的多维度标注。评估指标方面，针对情感触发对象以及认知评价描述这一思考过程，采用BERTScore指标；针对情感分类与情感强度，采用分类准确率、强度准确率、F1分数指标。强度准确的定义，是预测强度与标注强度之间的差值位于一定的阈值范围内。

然后，设计基于记忆增强的情感识别Agent框架。基于大语言模型，引入外部记忆模块。通过设计特定的指令微调策略，训练模型在进行情感判断时，主动检索历史对话中的关键事件与人物关系，实现基于记忆证据的情感推理。

最后，进行多维度评估与消融实验。选取现有情感识别SOTA模型和强大的闭源通用模型作为基线进行对比。并通过阶段对话历史长度的消融实验，验证长程记忆机制在情感识别中的实际贡献与有效性。


参考文献

[1] Picard, Rosalind W. "Affective computing-mit media laboratory perceptual computing section technical report no. 321." Cambridge, MA 2139 (1995): 92.

[2] Poria, Soujanya, et al. "Meld: A multimodal multi-party dataset for emotion recognition in conversations." Proceedings of the 57th annual meeting of the association for computational linguistics. 2019.

[3] Zahiri, Sayyed M., and Jinho D. Choi. "Emotion Detection on TV Show Transcripts with Sequence-Based Convolutional Neural Networks." AAAI Workshops. Vol. 18. 2018.

[4] Busso, Carlos, et al. "IEMOCAP: Interactive emotional dyadic motion capture database." Language resources and evaluation 42.4 (2008): 335-359.

[5] Li, Yanran, et al. "Dailydialog: A manually labelled multi-turn dialogue dataset." arXiv preprint arXiv:1710.03957 (2017).

[6] Xu, Xingle, et al. "AC-EIC: addressee-centered emotion inference in conversations." International Journal of Machine Learning and Cybernetics (2025): 1-18.

[7] Xu, Bo, et al. "Beyond linguistic cues: Fine-grained conversational emotion recognition via belief-desire modelling." Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024). 2024.

[8] Wang, Yan, et al. "Emotion recognition in conversation via dynamic personality." Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024). 2024.

[9] Mao, Rui, et al. "The biases of pre-trained language models: An empirical study on prompt-based sentiment analysis and emotion detection." IEEE transactions on affective computing 14.3 (2022): 1743-1753.

[10] Zhang, Wenxuan, et al. "Sentiment analysis in the era of large language models: A reality check." Findings of the Association for Computational Linguistics: NAACL 2024. 2024.

[11] Wang, Zengzhi, et al. "Is ChatGPT a good sentiment analyzer? A preliminary study." arXiv preprint arXiv:2304.04339 (2023).

[12] Lei, Shanglin, et al. "Instructerc: Reforming emotion recognition in conversation with a retrieval multi-task llms framework." CoRR (2023).

[13] Zhang, Yazhou, et al. "Dialoguellm: Context and emotion knowledge-tuned large language models for emotion recognition in conversations." Neural Networks (2025): 107901.

[14] Liu, Zhiwei, et al. "Emollms: A series of emotional large language models and annotation tools for comprehensive affective analysis." Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining. 2024.

[15] Hou, Guiyang, Yongliang Shen, and Weiming Lu. "Progressive tuning: Towards generic sentiment abilities for large language models." Findings of the association for computational linguistics ACL 2024. 2024.

[16] Cheng, Zebang, et al. "Emotion-llama: Multimodal emotion recognition and reasoning with instruction tuning." Advances in Neural Information Processing Systems 37 (2024): 110805-110853.

[17] Lee, Jaewook, et al. "Analyzing key factors influencing emotion prediction performance of vllms in conversational contexts." Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing. 2024.

[18] Zhang, Tenggan, et al. "Escot: Towards interpretable emotional support dialogue systems." arXiv preprint arXiv:2406.10960 (2024).

[19] Huang, Zhaopei, Jinming Zhao, and Qin Jin. "Ecr-chain: Advancing generative language models to better emotion-cause reasoners through reasoning chains." arXiv preprint arXiv:2405.10860 (2024).

[20] Sun, Xiaofei, et al. "Sentiment analysis through llm negotiations." arXiv preprint arXiv:2311.01876 (2023).

[21] Regan, Ciaran, et al. "Can generative agents predict emotion?." arXiv preprint arXiv:2402.04232 (2024).

[22] Zhang, Chengwen, Yuhao Zhang, and Bo Cheng. "RL-EMO: A reinforcement learning framework for multimodal emotion recognition." ICASSP 2024-2024 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP). IEEE, 2024.

[23] Maharana, Adyasha, et al. "Evaluating very long-term conversational memory of llm agents." arXiv preprint arXiv:2402.17753 (2024).

[24] Kim, Jiho, et al. "DialSim: A Real-Time Simulator for Evaluating Long-Term Multi-Party Dialogue Understanding of Conversation Systems." arXiv preprint arXiv:2406.13144 (2024).

[25] Ortony, Andrew, Gerald L. Clore, and Allan Collins. The cognitive structure of emotions. Cambridge university press, 2022.