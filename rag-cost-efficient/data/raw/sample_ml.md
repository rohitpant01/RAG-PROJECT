# Machine Learning Concepts: Embeddings, RAG, and Modern AI

Machine learning has evolved from a niche academic discipline into the backbone of modern technology, powering search engines, recommendation systems, autonomous vehicles, and conversational AI. Understanding the foundational concepts of machine learning is essential for anyone working in software engineering today. This guide covers key topics including embeddings, Retrieval-Augmented Generation (RAG), training paradigms, and practical considerations for deploying ML systems.

## Fundamentals of Machine Learning

Machine learning is a branch of artificial intelligence that enables systems to learn patterns from data and make predictions or decisions without being explicitly programmed. The three primary learning paradigms are supervised learning, unsupervised learning, and reinforcement learning.

Supervised learning trains models on labelled datasets where each input has a corresponding target output. Classification tasks (spam detection, image recognition) predict discrete categories, while regression tasks (house price prediction, temperature forecasting) predict continuous values. The model learns a mapping from inputs to outputs by minimising a loss function that measures prediction errors.

Unsupervised learning discovers hidden structure in unlabelled data. Clustering algorithms like K-Means and DBSCAN group similar data points together. Dimensionality reduction techniques like PCA and t-SNE compress high-dimensional data into lower-dimensional representations for visualisation and feature engineering. Autoencoders learn compressed representations by training a neural network to reconstruct its own input.

Reinforcement learning trains agents to make sequential decisions by rewarding desired behaviours and penalising undesired ones. The agent interacts with an environment, observes states, takes actions, and receives rewards. Deep reinforcement learning combines neural networks with RL algorithms and has achieved superhuman performance in games, robotics, and resource allocation.

## Gradient Descent and Optimisation

Gradient descent is the fundamental optimisation algorithm underlying most of modern machine learning. It works by computing the gradient (partial derivatives) of the loss function with respect to each model parameter, then updating parameters in the direction that reduces the loss.

Stochastic Gradient Descent (SGD) computes the gradient on a single training example at a time, introducing noise that can help escape local minima. Mini-batch gradient descent computes gradients on small batches (typically 32-256 examples), balancing the stability of full-batch gradient descent with the efficiency of SGD.

Modern optimisers like Adam (Adaptive Moment Estimation) combine momentum (tracking the exponential moving average of past gradients) with adaptive learning rates (scaling updates based on the second moment of gradients). Adam converges faster than vanilla SGD on many problems and requires less hyperparameter tuning.

Learning rate scheduling adjusts the learning rate during training. Common strategies include step decay (reducing the rate at fixed intervals), cosine annealing (smoothly decreasing and optionally restarting), and warmup schedules (starting with a small rate and gradually increasing). The choice of optimiser and learning rate schedule significantly affects training speed and final model quality.

## Word Embeddings and Vector Representations

A word embedding is a dense, low-dimensional vector representation of a word learned from large text corpora. Unlike one-hot encoding (which produces sparse vectors of dimension equal to vocabulary size), embeddings map words to continuous vector spaces where semantic relationships are preserved.

Word2Vec, developed by Mikolov et al. at Google, introduced two architectures: Skip-gram (predicting context words from a target word) and CBOW (predicting a target word from context). These models demonstrated that embeddings capture analogies: the vector operation `king - man + woman ≈ queen` emerges naturally from the training process.

GloVe (Global Vectors for Word Representation) learns embeddings by factorising the word co-occurrence matrix, combining the benefits of global statistical methods with local context windows. FastText from Facebook extends Word2Vec by representing words as bags of character n-grams, enabling meaningful embeddings for out-of-vocabulary words and morphologically rich languages.

Modern transformer-based models like BERT and sentence-transformers produce contextual embeddings where the same word receives different vectors depending on its surrounding context. Sentence-transformers (the `sentence-transformers` library) fine-tune transformer models to produce fixed-length embeddings for entire sentences or paragraphs, making them ideal for semantic search, clustering, and similarity computation.

The quality of embeddings can be measured through intrinsic evaluations (word similarity benchmarks, analogy tests) and extrinsic evaluations (performance on downstream tasks like classification or retrieval). For RAG systems, embedding quality directly determines retrieval accuracy.

## Retrieval-Augmented Generation (RAG)

Retrieval-Augmented Generation is an architecture that combines a retrieval component with a generative language model to produce grounded, factual answers. Instead of relying solely on the knowledge encoded in a language model's parameters, RAG systems retrieve relevant documents from an external knowledge base and feed them as context to the generator.

The RAG pipeline consists of several stages. First, documents are ingested and split into chunks of appropriate size. Each chunk is embedded into a vector representation using an embedding model. These vectors are stored in a vector database (such as ChromaDB, Pinecone, Weaviate, or Qdrant) that supports efficient similarity search.

At query time, the user's question is embedded using the same model. The vector database performs an approximate nearest neighbour (ANN) search to find the most similar chunks. These retrieved chunks are concatenated into a context string and inserted into a prompt template along with the user's question. A large language model (such as GPT-4, Gemini, or Claude) generates an answer grounded in the provided context.

Chunk size is a critical parameter in RAG systems. Smaller chunks (200-500 characters) improve retrieval precision because each chunk focuses on a specific topic, but they may lose important context that spans multiple paragraphs. Larger chunks (1000-2000 characters) retain more context but risk diluting the relevance signal when the query matches only a portion of the chunk. Chunk overlap (typically 10-20% of chunk size) ensures that information at chunk boundaries is not lost.

RAG evaluation requires measuring both retrieval quality and answer quality. Retrieval metrics include recall@k (fraction of relevant documents found in the top-k results), precision@k (fraction of top-k results that are relevant), Mean Reciprocal Rank (reciprocal of the rank of the first relevant document), and Normalised Discounted Cumulative Gain (accounts for the ranking position of relevant documents). Answer quality metrics include faithfulness (whether the answer is supported by the retrieved context), relevance (whether the answer addresses the question), and groundedness (whether the answer avoids hallucination beyond the context).

## Practical Considerations

Deploying machine learning models in production requires careful attention to data quality, model monitoring, and cost management. Data pipelines should include validation, deduplication, and versioning. Models should be monitored for concept drift (changes in the data distribution over time) and performance degradation.

Cost efficiency is particularly important for embedding models and LLM inference. Local embedding models like sentence-transformers eliminate per-query costs but require GPU memory. Cloud embedding APIs (OpenAI, Cohere, Google) offer convenience but charge per token. For high-volume applications, the cumulative cost of cloud embeddings can become significant, making local models the more economical choice.

Vector databases also present cost-latency tradeoffs. Open-source options like ChromaDB and FAISS run locally with zero hosting cost but require self-management and scale vertically. Managed services like Pinecone and Weaviate Cloud offer horizontal scaling and managed infrastructure but introduce per-vector storage and per-query costs that grow with scale.
