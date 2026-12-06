globalThis.Transformer = function(tIndex, L_param) {
	const dimensions = NetworkMeta.dimensions;
	const headDim = dimensions / NetworkMeta.heads;
	let L = L_param;

	this.RMSNorm = (xInputs, rmsGamma, rmsSumBuffer, rmsOutputBuffer) => {
		const xInputsPostRMSGamma = lmNetwork.RMSNorm_WEBGPU(xInputs, rmsGamma, rmsSumBuffer, rmsOutputBuffer);
		return xInputsPostRMSGamma;
	}

	this.generateVals = () => {
		this.vals = lmNetwork.matMul_dim_dim_WEBGPU(this.valueWeights, this.inputsPostRMS, lmNetwork.preBuffersByTransformer[tIndex].matMulV);
		this.valsByHead = this.vals;
	}

	this.generateKeys = () => {
		this.keys = lmNetwork.matMul_dim_dim_WEBGPU(this.keyWeights, this.inputsPostRMS, lmNetwork.preBuffersByTransformer[tIndex].matMulK);
		this.keysByHead = this.keys;
	}

	this.generateQueries = () => {
		this.queries = lmNetwork.matMul_dim_dim_WEBGPU(this.queryWeights, this.inputsPostRMS, lmNetwork.preBuffersByTransformer[tIndex].matMulQ);
		this.queriesByHead = this.queries;
	}

	if (NetworkMeta.CONFIG_QK_RMS) {
		this.QKRMSNormByHead = () => {
		    const pre = lmNetwork.preBuffersByTransformer[tIndex];
		    // 1) denominators per head/column
		    lmNetwork.colSumRMSNormByHead_WEBGPU(this.keysByHead,    pre.qkRmsK);
		    lmNetwork.colSumRMSNormByHead_WEBGPU(this.queriesByHead, pre.qkRmsQ);
		    // 2) normalize + gamma into fresh buffers, and re-point keysByHead/queriesByHead
		    this.keysByHead    = lmNetwork.RMSNormByHead_WEBGPU(this.keysByHead,    pre.qkRmsK, this.rmsGammaKeys,    pre.qkNormedK);
		    this.queriesByHead = lmNetwork.RMSNormByHead_WEBGPU(this.queriesByHead, pre.qkRmsQ, this.rmsGammaQueries, pre.qkNormedQ);
		};
	}

	this.applyRoPE = (keysOrQueriesByHead, ropeOutputBuffer) => {
		if (!lmNetwork.precomputedTheta) {
			const flatPrecomputedTheta = new Float32Array(headDim * L);

			const headPairs = headDim / 2;
			for (let colIndex = 0; colIndex < L; colIndex++) {
				for (let pairIndex = 0; pairIndex < headPairs; pairIndex++) {
					flatPrecomputedTheta[colIndex * headDim + pairIndex * 2] = Math.cos(colIndex / Math.pow(NetworkMeta.ropeDenomBase, (2 * pairIndex / headDim)));
					flatPrecomputedTheta[colIndex * headDim + pairIndex * 2 + 1] = (Math.sin(colIndex / Math.pow(NetworkMeta.ropeDenomBase, (2 * pairIndex / headDim))));
				}
			}
			
			lmNetwork.precomputedTheta = globalThis.prepareFastPrecomputedTheta(lmNetwork, flatPrecomputedTheta, headDim, L);
		}

		const keysOrQueriesByHeadPostRoPE = lmNetwork.RoPE_WEBGPU(keysOrQueriesByHead, lmNetwork.precomputedTheta, ropeOutputBuffer);
		return keysOrQueriesByHeadPostRoPE;
	}

	this.getAttentionScoresByHead = () => {	
		const attentionByHeadPreSoftmaxScaledMasked = lmNetwork.matMul_KtQ_WEBGPU(tIndex, this.queriesByHeadPostRoPE);
		this.attentionByHeadPostSoftmax = lmNetwork.softmaxByHead_WEBGPU(tIndex);
		this.valueScaledAttentionByHead = lmNetwork.matMulValsAttention_WEBGPU(tIndex);
	}

	// Linear attention for the current token (no RoPE, QK-RMS or K/V cache, as in the CUDA
	// linear layers): short conv over the last 4 raw projections + SiLU, per-head L2 norm of
	// keys and queries, gates from the RMS1 output, S = alpha * S + beta * k v^T, output S^T q.
	this.applyLinearAttention = () => {
		const linear = lmNetwork.preBuffersByTransformer[tIndex].linear;
		lmNetwork.shiftLinearAttentionWindows_WEBGPU(this.vals, this.keys, this.queries, tIndex);
		const conv = lmNetwork.shortConv_WEBGPU(this.linearAttention.convWeights, tIndex);
		const keysL2 = lmNetwork.L2NormByHead_WEBGPU(conv.keys, linear.l2Norms, linear.keysL2);
		const queriesL2 = lmNetwork.L2NormByHead_WEBGPU(conv.queries, linear.l2Norms, linear.queriesL2);
		lmNetwork.linearAttentionGates_WEBGPU(this.inputsPostRMS, this.linearAttention, tIndex);
		lmNetwork.linearAttentionStateUpdate_WEBGPU(conv.values, keysL2, tIndex);
		this.valueScaledAttentionByHead = lmNetwork.linearAttentionReadout_WEBGPU(queriesL2, tIndex);
	}

	if (NetworkMeta.CONFIG_QUERY_GATING) {
		this.generateGatedQueries = () => {
			this.gatedQueries = lmNetwork.matMul_dim_dim_WEBGPU(this.queryGateWeights, this.inputsPostRMS, lmNetwork.preBuffersByTransformer[tIndex].gatedQueries);
		}
		this.applySigmoidToGatedQueries = () => {
			this.gatedQueriesPostSigmoid = lmNetwork.applySigmoid_WEBGPU(this.gatedQueries, tIndex);
		}
		this.applyQueryGatingHadamard = () => {
			this.queryGatedValueScaledAttnByHead = lmNetwork.applyQueryGatingHadamard_WEBGPU(this.valueScaledAttentionByHead, this.gatedQueriesPostSigmoid, tIndex);
		}
	}

	this.projectConcatAttentionToOutput = () => {
		this.outputProjectedAttention = lmNetwork.matMul_dim_dim_WEBGPU(this.outputProjectionWeights, NetworkMeta.CONFIG_QUERY_GATING ? this.queryGatedValueScaledAttnByHead : this.valueScaledAttentionByHead, lmNetwork.preBuffersByTransformer[tIndex].outputProj);
	}

	this.addResidualInputsToConcatAttentionOutput = () => {
		this.outputProjectedAttentionScoresPlusResidualInputs = lmNetwork.elementWiseAdd_WEBGPU(this.outputProjectedAttention, this.inputs, lmNetwork.preBuffers.residual1);
	}

	this.applyFeedforwardToAttention = () => {
		const left1MatrixPreSilu = lmNetwork.matMul_FFN1_WEBGPU(this.feedForwardWeights1A, this.outputProjectedAttentionScoresPostRMS2, lmNetwork.preBuffersByTransformer[tIndex].ffn1a);
		const left1Matrix = lmNetwork.applySilu_WEBGPU(left1MatrixPreSilu, tIndex);
		const right1Matrix = lmNetwork.matMul_FFN1_WEBGPU(this.feedForwardWeights1B, this.outputProjectedAttentionScoresPostRMS2, lmNetwork.preBuffersByTransformer[tIndex].ffn1b);

		const final1Matrix = lmNetwork.applyHadamard_WEBGPU(left1Matrix, right1Matrix, tIndex);
		
		this.attentionPostFeedForward = lmNetwork.matMul_FFN2_WEBGPU(this.feedForwardWeights2, final1Matrix, tIndex);
	}

	this.getFinalTransformerOutputByAddingResidualToFFNResult = () => {
		this.finalTransformerOutput = lmNetwork.elementWiseAdd_WEBGPU(this.attentionPostFeedForward, this.outputProjectedAttentionScoresPlusResidualInputs, lmNetwork.preBuffers.residual2);
	}

	this.applyTransformChainToInputs = (downstreamInputs) => {
		this.inputs = downstreamInputs;
		this.inputsPostRMS = this.RMSNorm(this.inputs, this.rmsGamma, lmNetwork.preBuffersByTransformer[tIndex].rms1Sum, lmNetwork.preBuffersByTransformer[tIndex].rms1);

		this.generateVals();
		this.generateKeys();
		this.generateQueries();

		if (this.linearAttention) {
			this.applyLinearAttention();
		} else {
			if (NetworkMeta.CONFIG_QK_RMS) {
				this.QKRMSNormByHead();
			}

			if (NetworkMeta.CONFIG_ROPE !== false) {
				this.keysByHeadPostRoPE = this.applyRoPE(this.keysByHead, lmNetwork.preBuffersByTransformer[tIndex].ropeK);
				this.queriesByHeadPostRoPE = this.applyRoPE(this.queriesByHead, lmNetwork.preBuffersByTransformer[tIndex].ropeQ);
			} else {
				this.keysByHeadPostRoPE = this.keysByHead;
				this.queriesByHeadPostRoPE = this.queriesByHead;
			}
			lmNetwork.setNewValuesKeys_WEBGPU(this.valsByHead, this.keysByHeadPostRoPE, tIndex);

			this.getAttentionScoresByHead();
		}

		if (NetworkMeta.CONFIG_QUERY_GATING) {
			this.generateGatedQueries();
			this.applySigmoidToGatedQueries();
			this.applyQueryGatingHadamard();
		}

		this.projectConcatAttentionToOutput();
		this.addResidualInputsToConcatAttentionOutput();

		this.outputProjectedAttentionScoresPostRMS2 = this.RMSNorm(this.outputProjectedAttentionScoresPlusResidualInputs, this.rmsGamma2, lmNetwork.preBuffersByTransformer[tIndex].rms2Sum, lmNetwork.preBuffersByTransformer[tIndex].rms2);
		
		this.applyFeedforwardToAttention();
		this.getFinalTransformerOutputByAddingResidualToFFNResult();

		return this.finalTransformerOutput;
	}
}

globalThis.LmNetwork = function () {
  	this.init = async () => {
    	const adapter = await navigator.gpu.requestAdapter();
    	if (!adapter) throw new Error("WebGPU adapter not available");
    	this.webgpuDevice = await adapter.requestDevice();
  	}
	
	this.setShaders = () => {	
		if (!this.load_dim_dim_weights_WEBGPU) {
			const dimDimShaderCode = `
				@group(0) @binding(0) var<storage, read> input: array<f32>;
				@group(0) @binding(1) var<storage, read_write> output: array<f32>;
				
				@compute @workgroup_size(8, 8)
				fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
					let col = global_id.x;
					let row = global_id.y;
					let dimensions = ${dimensions}u;
					
					if (col < dimensions && row < dimensions) {
						let index = row * dimensions + col;
						output[index] = input[index];
					}
				}
			`;

			this.load_dim_dim_weights_WEBGPU = function(weightMatrix) {			
				const flatInput = new Float32Array(dimensions * dimensions);
				for (let row = 0; row < dimensions; row++) {
					for (let col = 0; col < dimensions; col++) {
						flatInput[row * dimensions + col] = weightMatrix[row][col];
					}
				}

				return executeDimDimWeightLoading(this, flatInput, dimensions, dimDimShaderCode);
			};
		}

		if (!this.load_rms_weights_WEBGPU) {
			const rmsShaderCode = `
				@group(0) @binding(0) var<storage, read> input: array<f32>;
				@group(0) @binding(1) var<storage, read_write> output: array<f32>;
				
				@compute @workgroup_size(64)
				fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
					let index = global_id.x;
					let dimensions = ${dimensions}u;
					
					if (index < dimensions) {
						output[index] = input[index];
					}
				}
			`;

			this.load_rms_weights_WEBGPU = function(weightMatrix) {
				const flatInput = new Float32Array(weightMatrix);		
				return executeRmsWeightLoading(this, flatInput, dimensions, rmsShaderCode);
			};
		}
		
		if (!this.load_ffn1_weights_WEBGPU) {
			const ffn1ShaderCode = `
				@group(0) @binding(0) var<storage, read> input: array<f32>;
				@group(0) @binding(1) var<storage, read_write> output: array<f32>;
				
				@compute @workgroup_size(8, 8)
				fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
					let col = global_id.x;
					let row = global_id.y;
					let numCols = ${dimensions}u;
					let numRows = ${NetworkMeta.ffnDim}u;
					
					if (col < numCols && row < numRows) {
						let index = row * numCols + col;
						output[index] = input[index];
					}
				}
			`;

			this.load_ffn1_weights_WEBGPU = function(weightMatrix) {
				const numRows = NetworkMeta.ffnDim;
				const numCols = dimensions;
				
				const flatInput = new Float32Array(numRows * numCols);
				for (let row = 0; row < numRows; row++) {
					for (let col = 0; col < numCols; col++) {
						flatInput[row * numCols + col] = weightMatrix[row][col];
					}
				}

				return executeFfn1WeightLoading(this, flatInput, numRows, numCols, ffn1ShaderCode);
			};
		}
		
		if (!this.load_ffn2_weights_WEBGPU) {
			const ffn2ShaderCode = `
				@group(0) @binding(0) var<storage, read> input: array<f32>;
				@group(0) @binding(1) var<storage, read_write> output: array<f32>;
				
				@compute @workgroup_size(8, 8)
				fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
					let col = global_id.x;
					let row = global_id.y;
					let numCols = ${NetworkMeta.ffnDim}u;
					let numRows = ${dimensions}u;
					
					if (col < numCols && row < numRows) {
						let index = row * numCols + col;
						output[index] = input[index];
					}
				}
			`;

			this.load_ffn2_weights_WEBGPU = function(weightMatrix) {
				const numRows = dimensions;
				const numCols = NetworkMeta.ffnDim;
				
				const flatInput = new Float32Array(numRows * numCols);
				for (let row = 0; row < numRows; row++) {
					for (let col = 0; col < numCols; col++) {
						flatInput[row * numCols + col] = weightMatrix[row][col];
					}
				}

				return executeFfn2WeightLoading(this, flatInput, numRows, numCols, ffn2ShaderCode);
			};
		}

		if (!this.load_token_embeddings_WEBGPU) {
			const numRows = vocabSize;
			const numCols = dimensions;

			const tokenEmbeddingsShaderCode = `
				@group(0) @binding(0) var<storage, read> input: array<f32>;
				@group(0) @binding(1) var<storage, read_write> output: array<f32>;
				
				@compute @workgroup_size(8, 8)
				fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
					let col = global_id.x;
					let row = global_id.y;
					let numCols = ${numCols}u;
					let numRows = ${numRows}u;
					
					if (col < numCols && row < numRows) {
						let inputIndex = row * numCols + col;
						let outputIndex = row * numCols + col;
						output[outputIndex] = input[inputIndex];
					}
				}
			`;

			this.load_token_embeddings_WEBGPU = function(weightMatrix) {			
				const flatInput = new Float32Array(numRows * numCols);
				for (let row = 0; row < numRows; row++) {
					for (let col = 0; col < numCols; col++) {
						flatInput[row * numCols + col] = weightMatrix[row][col];
					}
				}

				return executeTokenEmbeddingsWeightLoading(this, flatInput, numRows, numCols, tokenEmbeddingsShaderCode);
			};
		}

		if (!this.setInputTokenEmbeddings_WEBGPU) {
			const shaderCode = `
				@group(0) @binding(0) var<storage, read> indices: array<u32>;
				@group(0) @binding(1) var<storage, read> tokenEmbeddings: array<f32>;
				@group(0) @binding(2) var<storage, read> rightEndIndexArr: array<u32>;
				@group(0) @binding(3) var<storage, read_write> output: array<f32>;
				
				@compute @workgroup_size(32)
				fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {					
					const dimensions = ${dimensions}u;
					let row = global_id.x; // dimensions

					if (row >= dimensions) {
						return;
					}

					let current_L_index = rightEndIndexArr[0];
					let tokenIndex = indices[current_L_index];
					let embeddingIndex = tokenIndex * dimensions + row;
					output[row] = tokenEmbeddings[embeddingIndex];
				}
			`;

			this.setInputTokenEmbeddings_WEBGPU = function(tokenEmbeddings) {
				return executeFastSetInputTokenEmbeddings(this, tokenEmbeddings.buffer, dimensions, shaderCode);
			};
		}

		if (!this.RMSNorm_WEBGPU) {
			const shaderCode_RMS_sum = `
				@group(0) @binding(0) var<storage, read> xInputs: array<f32>;
				@group(0) @binding(1) var<storage, read_write> output: array<f32>;
				
				var<workgroup> sumArr: array<f32, 64>;

				@compute @workgroup_size(64)
				fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
					let tId = global_id.x;

					var sum = 0.0f;
					for (var i = tId; i < ${dimensions}u; i+= 64u) {
						sum += (xInputs[i] * xInputs[i]);
					}

					sumArr[tId] = sum;
					workgroupBarrier(); 

					for (var reductionSize = 32u; reductionSize > 0u; reductionSize /= 2u) {
						if (tId < reductionSize) {
							sumArr[tId] = (sumArr[tId] + sumArr[tId + reductionSize]);
						}

						workgroupBarrier();
					}

					if (tId == 0u) {
						let denominator = sqrt((sumArr[0] / f32(${dimensions})) + 1e-8);
						output[0] = denominator;	
					}
				}
			`;

			const shaderCode_RMS_by_coord = `
				@group(0) @binding(0) var<storage, read> xInputs: array<f32>;
				@group(0) @binding(1) var<storage, read> rmsSum: array<f32>;
				@group(0) @binding(2) var<storage, read> rmsGamma: array<f32>;				
				@group(0) @binding(3) var<storage, read_write> output: array<f32>;

				@compute @workgroup_size(32)
				fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
					let row = global_id.x;
					if (row >= ${dimensions}u) {
						return;
					}
					
					let normalized = xInputs[row] / rmsSum[0];
					output[row] = normalized * rmsGamma[row];
				}
			`;

			this.RMSNorm_WEBGPU = function(xInputs, rmsGamma, rmsSumBuffer, rmsOutputBuffer) {
				return executeFastRMSNorm(this, xInputs.buffer, rmsGamma.buffer, dimensions, shaderCode_RMS_sum, shaderCode_RMS_by_coord, rmsSumBuffer, rmsOutputBuffer);
			};
		}

		if (NetworkMeta.CONFIG_QK_RMS && !this.colSumRMSNormByHead_WEBGPU) {
			const shaderCode_QK_RMS_sum = `
				@group(0) @binding(0) var<storage, read> xInputs: array<f32>;
				@group(0) @binding(1) var<storage, read_write> output: array<f32>;
				
				var<workgroup> sumArr: array<f32, 32>;

				@compute @workgroup_size(32)
				fn main(
					@builtin(workgroup_id) workgroupId: vec3<u32>,
					@builtin(local_invocation_index) tId: u32
				) {
					let headIndex = workgroupId.x;
					let headDim = ${headDim}u;
					let headOffset = headIndex * headDim;

					var sum = 0.0f;
					for (var i = headOffset + tId; i < headOffset + headDim; i+= 32u) {
						sum += (xInputs[i] * xInputs[i]);
					}

					sumArr[tId] = sum;
					workgroupBarrier(); 

					for (var reductionSize = 16u; reductionSize > 0u; reductionSize /= 2u) {
						if (tId < reductionSize) {
							sumArr[tId] = (sumArr[tId] + sumArr[tId + reductionSize]);
						}
						workgroupBarrier();
					}

					if (tId == 0u) {
						let denominator = sqrt((sumArr[0] / f32(${headDim})) + 1e-8);
						output[headIndex] = denominator;	
					}
				}
			`;

			const shaderCode_QK_RMS_by_coord = `
				@group(0) @binding(0) var<storage, read> xInputs: array<f32>;
				@group(0) @binding(1) var<storage, read> rmsSumByHead: array<f32>;
				@group(0) @binding(2) var<storage, read> rmsGamma: array<f32>;				
				@group(0) @binding(3) var<storage, read_write> output: array<f32>;

				@compute @workgroup_size(32)
				fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
					let row = global_id.x;
					if (row >= ${dimensions}u) {
						return;
					}
					
					let headIndex = row / ${headDim}u;
					let normalized = xInputs[row] / rmsSumByHead[headIndex];					
					output[row] = normalized * rmsGamma[row];
				}				
			`

			this.colSumRMSNormByHead_WEBGPU = function(xInputs, colSumRMSByHeadOutputBuffer) {
				return executeFastColSumRMSNormByHead(this, xInputs.buffer, heads, shaderCode_QK_RMS_sum, colSumRMSByHeadOutputBuffer);
			};
			this.RMSNormByHead_WEBGPU = function(xInputs, denominatorBuffer, rmsGamma, outputBuffer) {
				return executeFastRMSNormByHead(this, xInputs.buffer, denominatorBuffer, rmsGamma.buffer, dimensions, shaderCode_QK_RMS_by_coord, outputBuffer);
			};
		}

		if (!this.matMul_dim_dim_WEBGPU) {
			const shaderCode = `
				@group(0) @binding(0) var<storage, read> a: array<f32>;
				@group(0) @binding(1) var<storage, read> b: array<f32>;
				@group(0) @binding(2) var<storage, read_write> output: array<f32>;
				
				@compute @workgroup_size(32)
				fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
					let row = global_id.x; // dimensions				
					let dimensions = ${dimensions}u;
					if (row >= dimensions) {
						return;
					}
					
					let rowOffset = row * dimensions;

					var sum: f32 = 0.0;
					for (var i: u32 = 0u; i < dimensions; i = i + 1u) {
						let aIndex = rowOffset + i;
						let bIndex = i;
						sum = sum + (a[aIndex] * b[bIndex]);
					}
					output[row] = sum;
				}
			`;

			this.matMul_dim_dim_WEBGPU = function(a, b, outputBuffer) {
				return executeFastMatMulDimDim(this, a.buffer, b.buffer, dimensions, shaderCode, outputBuffer);
			};
		}

		if (!this.RoPE_WEBGPU) {
			const headPairs = headDim / 2;

			const shaderCode = `
				@group(0) @binding(0) var<storage, read> input: array<f32>;
				@group(0) @binding(1) var<storage, read> theta: array<f32>;
				@group(0) @binding(2) var<storage, read_write> output: array<f32>;
				
				@compute @workgroup_size(2, 32)
				fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {				
					let headIndex = global_id.x;
					let pair = global_id.y; // headPairs (headDim / 2)

					let heads = ${heads}u;
					let headPairs = ${headPairs}u;

					if (headIndex >= heads || pair >= headPairs) {
						return;
					}

					let headDim = ${headDim}u;
					let headOffset = headIndex * headDim;

					let headRelativeRow = pair * 2u; // always even!
					let globalRow = headOffset + headRelativeRow;

					// theta lookup: headRelativeRow + (0 for cos, 1 for sin)
					let cosVal = theta[headRelativeRow];
					let sinVal = theta[headRelativeRow + 1u];

					let x: f32 = input[globalRow];
					let y: f32 = input[globalRow + 1u];

					// even: cos * x - sin * y
					output[globalRow] = cosVal * x - sinVal * y;
					// odd: sin * x + cos * y
					output[globalRow + 1u] = sinVal * x + cosVal * y;
				}
			`;

			this.RoPE_WEBGPU = function(keysOrQueriesByHead, precomputedTheta, ropeOutputBuffer) {
				return executeFastRoPE(this, keysOrQueriesByHead.buffer, precomputedTheta, headDim, heads, shaderCode, ropeOutputBuffer);
			};
		}

		if (!this.matMul_KtQ_WEBGPU) {
			const sqrtHeadDim = Math.sqrt(headDim);

			const shaderCode = `
				@group(0) @binding(0) var<storage, read> keys: array<f32>;
				@group(0) @binding(1) var<storage, read> queries: array<f32>;
				@group(0) @binding(2) var<storage, read> rightEndIndexArr: array<u32>;
				@group(0) @binding(3) var<storage, read_write> output: array<f32>;
				
				@compute @workgroup_size(2, 32)
				fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
					let headIndex = global_id.x;
					let outRow = global_id.y;

					let heads = ${heads}u;
					let L = ${L}u;

					if (headIndex >= heads || outRow >= L) {
						return;
					}

					let outputHeadOffset = headIndex * L;
					let outputIndex = outputHeadOffset + outRow;

					if (outRow > rightEndIndexArr[0]) {
						output[outputIndex] = 0.0f; // mask
						return;
					}

					let headDim = ${headDim}u;
					let sqrtHeadDim = ${sqrtHeadDim}f;

					let inputHeadOffset = headIndex * headDim;
					let kHeadOffset = inputHeadOffset * L;
					let kHeadRowOffset = kHeadOffset + outRow;

					var sum: f32 = 0.0;
					for (var i: u32 = 0u; i < headDim; i = i + 1u) {
						sum = sum + keys[kHeadRowOffset + i * L] * queries[inputHeadOffset + i];
					}
					output[outputIndex] = sum / sqrtHeadDim;
				}
			`;

			this.matMul_KtQ_WEBGPU = function(tIndex, queries) {
				return executeFastKtQ(this, heads, L, shaderCode, tIndex, queries.buffer);
			};
		}

		if (!this.softmaxByHead_WEBGPU) {
			const col_max_sum_softmax_shader = `
			@group(0) @binding(0) var<storage, read> attnScores: array<f32>;
			@group(0) @binding(1) var<storage, read> rightEndIndexArr: array<u32>;
			@group(0) @binding(2) var<storage, read_write> maxOutput: array<f32>;
			@group(0) @binding(3) var<storage, read_write> sumOutput: array<f32>;				
			
			var<workgroup> maxArr: array<f32, 32>;
			var<workgroup> sumArr: array<f32, 32>;

			@compute @workgroup_size(32)
			fn main(
				@builtin(workgroup_id) workgroupId: vec3<u32>,
				@builtin(local_invocation_index) tId: u32
			) {
				let headIndex = workgroupId.x;
				let L = ${L}u;
				let headOffset = headIndex * L;
				let current_L_index = rightEndIndexArr[0];

				var localMax: f32 = -3.402823e+38f;
				for (var i = tId; i <= current_L_index; i = i + 32u) {
					let attnVal = attnScores[headOffset + i];
					if (attnVal > localMax) {
						localMax = attnVal;
					}
				}
				maxArr[tId] = localMax;
				workgroupBarrier(); 


				for (var reductionSize = 16u; reductionSize > 0u; reductionSize /= 2u) {
					if (tId < reductionSize) {
						if (maxArr[tId + reductionSize] > maxArr[tId]) {
							maxArr[tId] = maxArr[tId + reductionSize];
						}
					}
					workgroupBarrier();
				}

				let headMax = maxArr[0];

				if (tId == 0u) {
					maxOutput[headIndex] = headMax;
				}

				var localSum: f32 = 0.0f;
				for (var i = tId; i <= current_L_index; i = i + 32u) {
					localSum += exp(attnScores[headOffset + i] - headMax);
				}
				sumArr[tId] = localSum;
				workgroupBarrier();

				for (var reductionSize = 16u; reductionSize > 0u; reductionSize /= 2u) {
					if (tId < reductionSize) {
						sumArr[tId] = (sumArr[tId] + sumArr[tId + reductionSize]);
					}
					workgroupBarrier();
				}

				if (tId == 0u) {
					sumOutput[headIndex] = sumArr[0];
				}
			}
			`;

			const col_per_coord_softmax_shader = `
			@group(0) @binding(0) var<storage, read> attnScores: array<f32>;
			@group(0) @binding(1) var<storage, read> maxByCol: array<f32>;
			@group(0) @binding(2) var<storage, read> sumByCol: array<f32>;
			@group(0) @binding(3) var<storage, read> rightEndIndexArr: array<u32>;
			@group(0) @binding(4) var<storage, read_write> softmaxAttnScores: array<f32>;

			@compute @workgroup_size(32)
			fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
				let rowIndex = global_id.x;
				let L = ${L}u;
				if (rowIndex >= (${heads}u * L)) {
					return;
				}

				let headIndex = rowIndex / L;
				let headOffset = headIndex * L;
				let headRelativeRow = rowIndex - headOffset;

				if (headRelativeRow > rightEndIndexArr[0]) {
					softmaxAttnScores[rowIndex] = 0.0f; // masking
					return;
				}

				softmaxAttnScores[rowIndex] = exp(attnScores[rowIndex] - maxByCol[headIndex]) / sumByCol[headIndex];
			}
			`;

			this.softmaxByHead_WEBGPU = function(tIndex) {
				return executeFastSoftmaxByHead(this, heads, L, col_max_sum_softmax_shader, col_per_coord_softmax_shader, tIndex);
			}
		}

		if (!this.matMulValsAttention_WEBGPU) {
			const shaderCode = `
				@group(0) @binding(0) var<storage, read> vals: array<f32>;
				@group(0) @binding(1) var<storage, read> attention: array<f32>;
				@group(0) @binding(2) var<storage, read> rightEndIndexArr: array<u32>;
				@group(0) @binding(3) var<storage, read_write> output: array<f32>;
				
				@compute @workgroup_size(2, 32)
				fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
					let headIndex = global_id.x;
					let outRow = global_id.y;

					let heads = ${heads}u;
					let headDim = ${headDim}u;
					let L = ${L}u;

					if (headIndex >= heads || outRow >= headDim) {
						return;
					}

					let attentionHeadOffset = headIndex * L;
					let valuesHeadRowOffset = (headDim * headIndex + outRow) * L;

					let outputIndex = headIndex * headDim + outRow;
					let current_L_index = rightEndIndexArr[0];

					var sum: f32 = 0.0f;
					for (var i: u32 = 0u; i <= current_L_index; i = i + 1u) {
						sum = sum + vals[valuesHeadRowOffset + i] * attention[attentionHeadOffset + i];
					}
					output[outputIndex] = sum;
				}
			`;

			this.matMulValsAttention_WEBGPU = function(tIndex) {
				return executeFastMatMulValsAttention(this, headDim, heads, shaderCode, tIndex);
			};
		}

		if (NetworkMeta.CONFIG_QUERY_GATING && !this.applySigmoid_WEBGPU) {
			const shaderCode = `
				@group(0) @binding(0) var<storage, read> input: array<f32>;
				@group(0) @binding(1) var<storage, read_write> output: array<f32>;

				@compute @workgroup_size(32)
				fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
					let row = global_id.x; // dimensions
					if (row >= ${dimensions}u) {
						return;
					}

					let x = input[row];
					// Sigmoid: 1 / (1 + exp(-x))
					output[row] = 1.0 / (1.0 + exp(-x));
				}
			`;

			this.applySigmoid_WEBGPU = function(input, tIndex) {
				return executeFastSigmoid(this, input.buffer, dimensions, shaderCode, tIndex);
			};
		}

		if (!this.applyQueryGatingHadamard_WEBGPU) {
			const shaderCode = `
				@group(0) @binding(0) var<storage, read> left: array<f32>;
				@group(0) @binding(1) var<storage, read> right: array<f32>;
				@group(0) @binding(2) var<storage, read_write> output: array<f32>;

				@compute @workgroup_size(32)
				fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
					let row = global_id.x; // dimensions
					if (row >= ${dimensions}u) {
						return;
					}

					output[row] = left[row] * right[row];
				}
			`;

			this.applyQueryGatingHadamard_WEBGPU = function(left, right, tIndex) {
				return executeFastQueryGatingHadamard(this, left.buffer, right.buffer, dimensions, shaderCode, tIndex);
			};
		}

		if (!this.elementWiseAdd_WEBGPU) {
			const shaderCode = `
				@group(0) @binding(0) var<storage, read> a: array<f32>;
				@group(0) @binding(1) var<storage, read> b: array<f32>;
				@group(0) @binding(2) var<storage, read_write> output: array<f32>;
				
				@compute @workgroup_size(32)
				fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
					let row = global_id.x; // dimensions
					if (row >= ${dimensions}u) {
						return;
					}
					
					output[row] = a[row] + b[row];
				}
			`;

			this.elementWiseAdd_WEBGPU = function(a, b, outputBuffer) {
				return executeFastElementWiseAdd(this, a.buffer, b.buffer, dimensions, shaderCode, outputBuffer);
			};
		}

		if (!this.matMul_FFN1_WEBGPU) {
			const ffnDim = NetworkMeta.ffnDim;

			const shaderCode = `
				@group(0) @binding(0) var<storage, read> weights: array<f32>;
				@group(0) @binding(1) var<storage, read> input: array<f32>;
				@group(0) @binding(2) var<storage, read_write> output: array<f32>;
				
				@compute @workgroup_size(32)
				fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
					let row = global_id.x; // dimensions
					if (row >= ${ffnDim}u) {
						return;
					}
					let dimensions = ${dimensions}u;
					let weightRowOffset = row * dimensions;

					var sum: f32 = 0.0f;
					for (var i: u32 = 0u; i < dimensions; i = i + 1u) {
						sum = sum + weights[weightRowOffset + i] * input[i];
					}
					output[row] = sum;
				}
			`;

			this.matMul_FFN1_WEBGPU = function(weights, input, ffnOutputBuffer) {
				return executeFastMatMulFFN1(this, weights.buffer, input.buffer, ffnDim, shaderCode, ffnOutputBuffer);
			};
		}
		
		if (!this.applySilu_WEBGPU) {
			const ffnDim = NetworkMeta.ffnDim;
			
			const shaderCode = `
				@group(0) @binding(0) var<storage, read> input: array<f32>;
				@group(0) @binding(1) var<storage, read_write> output: array<f32>;

				@compute @workgroup_size(32)
				fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
					let row = global_id.x;
					if (row >= ${ffnDim}u) {
						return;
					}
					
					let x = input[row];
					// SiLU: x / (1 + exp(-x))
					output[row] = x / (1.0 + exp(-x));
				}
			`;

			this.applySilu_WEBGPU = function(input, tIndex) {
				return executeFastSilu(this, input.buffer, ffnDim, shaderCode, tIndex);
			};
		}

		if (!this.applyHadamard_WEBGPU) {
			const ffnDim = NetworkMeta.ffnDim;
			
			const shaderCode = `
				@group(0) @binding(0) var<storage, read> left: array<f32>;
				@group(0) @binding(1) var<storage, read> right: array<f32>;
				@group(0) @binding(2) var<storage, read_write> output: array<f32>;
				
				@compute @workgroup_size(32)
				fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
					let row = global_id.x;
					if (row >= ${ffnDim}u) {
						return;
					}

					output[row] = left[row] * right[row];
				}
			`;

			this.applyHadamard_WEBGPU = function(left, right, tIndex) {
				return executeFastHadamard(this, left.buffer, right.buffer, ffnDim, shaderCode, tIndex);
			};
		}

		if (!this.matMul_FFN2_WEBGPU) {
			const ffnDim = NetworkMeta.ffnDim;

			const shaderCode = `
				@group(0) @binding(0) var<storage, read> weights: array<f32>;
				@group(0) @binding(1) var<storage, read> input: array<f32>;
				@group(0) @binding(4) var<storage, read_write> output: array<f32>;
				
				@compute @workgroup_size(32)
				fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
					let row = global_id.x;					
					if (row >= ${dimensions}u) {
						return;
					}
					let ffnDim = ${ffnDim}u;
					let weightRowOffset = ffnDim * row;

					var sum: f32 = 0.0;
					for (var i: u32 = 0u; i < ffnDim; i = i + 1u) {
						sum = sum + weights[weightRowOffset + i] * input[i];
					}					
					output[row] = sum;
				}
			`;

			this.matMul_FFN2_WEBGPU = function(weights, input, tIndex) {
				return executeFastMatMulFFN2(this, weights.buffer, input.buffer, dimensions, shaderCode, tIndex);
			}
		}

		if (!this.matMul_vocab_WEBGPU) {
			const shaderCode = `
				@group(0) @binding(0) var<storage, read> embeddings: array<f32>;
				@group(0) @binding(1) var<storage, read> input: array<f32>;
				@group(0) @binding(2) var<storage, read_write> output: array<f32>;
				
				@compute @workgroup_size(32)
				fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
					let row = global_id.x;					
					if (row >= ${vocabSize}u) {
						return;
					}
					let dimensions = ${dimensions}u;
					let vocabRowOffset = dimensions * row;

					var sum: f32 = 0.0;
					for (var i: u32 = 0u; i < dimensions; i = i + 1u) {
						sum = sum + embeddings[vocabRowOffset + i] * input[i];
					}
					output[row] = sum;
				}
			`;

			this.matMul_vocab_WEBGPU = function(embeddings, input) {		
				return executeFastMatMulVocab(this, embeddings.buffer, input.buffer, vocabSize, shaderCode);
			};
		}

		// new shader find max among vocab scores
		const vocab_scores_max_shader = `
			@group(0) @binding(0) var<storage, read> vocabScores: array<f32>;
			@group(0) @binding(1) var<storage, read> rightEndIndexArr: array<u32>;
			@group(0) @binding(2) var<storage, read_write> indices: array<u32>;
			
			var<workgroup> maxArr: array<f32, 128>;
			var<workgroup> maxIndexArr: array<u32, 128>;

			@compute @workgroup_size(128)
			fn main(
				@builtin(workgroup_id) workgroupId: vec3<u32>,
				@builtin(local_invocation_index) tId: u32
			) {
				var localMax: f32 = -3.402823e+38f;
				var localMaxIndex: u32 = 0;
				for (var i = tId; i < ${vocabSize}u; i = i + 128u) {
					let attnVal = vocabScores[i];
					if (attnVal > localMax) {
						localMax = attnVal;
						localMaxIndex = i;
					}
				}
				maxArr[tId] = localMax;
				maxIndexArr[tId] = localMaxIndex;
				workgroupBarrier(); 

				for (var reductionSize = 64u; reductionSize > 0u; reductionSize /= 2u) {
					if (tId < reductionSize) {
						if (maxArr[tId + reductionSize] > maxArr[tId]) {
							maxArr[tId] = maxArr[tId + reductionSize];
							maxIndexArr[tId] = maxIndexArr[tId + reductionSize]; 
						}
					}
					workgroupBarrier();
				}

				if (tId == 0u) {
					indices[rightEndIndexArr[0] + 1u] = maxIndexArr[0];
				}
			}
		`;

		// NEEDS FIXING TO let index = rightEndIndexArr[0] + ${L}u * row;
		// ONLY WORKS DUE TO AI COMPENSATING WHEN CALLING MY HAND-WRITTEN SHADER!
		const set_new_values_keys_shader = `
			@group(0) @binding(0) var<storage, read> newTokenValues: array<f32>;
			@group(0) @binding(1) var<storage, read> newTokenKeys: array<f32>;
			@group(0) @binding(2) var<storage, read> rightEndIndexArr: array<u32>;
			@group(0) @binding(3) var<storage, read_write> values: array<f32>;
			@group(0) @binding(4) var<storage, read_write> keys: array<f32>;
		
			@compute @workgroup_size(32)
			fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
				let row = global_id.x;	
				if (row >= ${dimensions}u) {
					return;
				}

				let index = rightEndIndexArr[0] + 1u + ${L}u * row;
				values[index] = newTokenValues[row];
				keys[index] = newTokenKeys[row];
		}			
		`

		// 2-stage parallel top-5 + online-softmax shaders (used when topK is 2..5; topK = 1 stays on
		// vocab_scores_max_shader untouched). Stage 1 launches 64 workgroups x 64 threads (4,096 threads)
		// with coalesced reads across the vocabulary; Stage 2 reduces the 64 block summaries in 1 workgroup
		// of 64 threads, writes top-1 into indices[pos + 1] and packs [idx0..4, bitcast<u32>(prob0..4)].
		const vocab_scores_topk_stage1_shader = `
			@group(0) @binding(0) var<storage, read> vocabScores: array<f32>;
			@group(0) @binding(1) var<storage, read_write> partialVals: array<f32>;
			@group(0) @binding(2) var<storage, read_write> partialIdxs: array<u32>;
			@group(0) @binding(3) var<storage, read_write> partialStats: array<f32>;

			var<workgroup> wgVals: array<f32, 320>;
			var<workgroup> wgIdxs: array<u32, 320>;
			var<workgroup> wgMax: array<f32, 64>;
			var<workgroup> wgSumExp: array<f32, 64>;

			@compute @workgroup_size(64)
			fn main(
				@builtin(workgroup_id) workgroupId: vec3<u32>,
				@builtin(local_invocation_index) tId: u32
			) {
				let NEG_INF: f32 = -3.4028234e+38f;
				var v0: f32 = NEG_INF; var i0: u32 = 0u;
				var v1: f32 = NEG_INF; var i1: u32 = 0u;
				var v2: f32 = NEG_INF; var i2: u32 = 0u;
				var v3: f32 = NEG_INF; var i3: u32 = 0u;
				var v4: f32 = NEG_INF; var i4: u32 = 0u;

				var localMax: f32 = NEG_INF;
				var localSumExp: f32 = 0.0f;

				let gid: u32 = workgroupId.x * 64u + tId;
				for (var idx: u32 = gid; idx < ${vocabSize}u; idx = idx + 4096u) {
					let x: f32 = vocabScores[idx];

					if (localSumExp == 0.0f) {
						localMax = x;
						localSumExp = 1.0f;
					} else if (x > localMax) {
						localSumExp = localSumExp * exp(localMax - x) + 1.0f;
						localMax = x;
					} else {
						localSumExp = localSumExp + exp(x - localMax);
					}

					if (x > v4) {
						if (x > v0) {
							v4 = v3; i4 = i3;
							v3 = v2; i3 = i2;
							v2 = v1; i2 = i1;
							v1 = v0; i1 = i0;
							v0 = x;  i0 = idx;
						} else if (x > v1) {
							v4 = v3; i4 = i3;
							v3 = v2; i3 = i2;
							v2 = v1; i2 = i1;
							v1 = x;  i1 = idx;
						} else if (x > v2) {
							v4 = v3; i4 = i3;
							v3 = v2; i3 = i2;
							v2 = x;  i2 = idx;
						} else if (x > v3) {
							v4 = v3; i4 = i3;
							v3 = x;  i3 = idx;
						} else {
							v4 = x;  i4 = idx;
						}
					}
				}

				let base: u32 = tId * 5u;
				wgVals[base]      = v0; wgIdxs[base]      = i0;
				wgVals[base + 1u] = v1; wgIdxs[base + 1u] = i1;
				wgVals[base + 2u] = v2; wgIdxs[base + 2u] = i2;
				wgVals[base + 3u] = v3; wgIdxs[base + 3u] = i3;
				wgVals[base + 4u] = v4; wgIdxs[base + 4u] = i4;
				wgMax[tId] = localMax;
				wgSumExp[tId] = localSumExp;
				workgroupBarrier();

				for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
					if (tId < stride) {
						let other: u32 = tId + stride;
						let aBase: u32 = tId * 5u;
						let bBase: u32 = other * 5u;
						var pa: u32 = 0u;
						var pb: u32 = 0u;
						var outV: array<f32, 5>;
						var outI: array<u32, 5>;
						for (var k: u32 = 0u; k < 5u; k = k + 1u) {
							let va: f32 = wgVals[aBase + pa];
							let vb: f32 = wgVals[bBase + pb];
							let ia: u32 = wgIdxs[aBase + pa];
							let ib: u32 = wgIdxs[bBase + pb];
							if (va > vb || (va == vb && ia <= ib)) {
								outV[k] = va;
								outI[k] = ia;
								pa = pa + 1u;
							} else {
								outV[k] = vb;
								outI[k] = ib;
								pb = pb + 1u;
							}
						}
						for (var k: u32 = 0u; k < 5u; k = k + 1u) {
							wgVals[aBase + k] = outV[k];
							wgIdxs[aBase + k] = outI[k];
						}

						let sA: f32 = wgSumExp[tId];
						let sB: f32 = wgSumExp[other];
						if (sA == 0.0f) {
							wgMax[tId] = wgMax[other];
							wgSumExp[tId] = sB;
						} else if (sB > 0.0f) {
							let mA: f32 = wgMax[tId];
							let mB: f32 = wgMax[other];
							let m: f32 = max(mA, mB);
							wgMax[tId] = m;
							wgSumExp[tId] = sA * exp(mA - m) + sB * exp(mB - m);
						}
					}
					workgroupBarrier();
				}

				if (tId == 0u) {
					let bOut: u32 = workgroupId.x * 5u;
					for (var k: u32 = 0u; k < 5u; k = k + 1u) {
						partialVals[bOut + k] = wgVals[k];
						partialIdxs[bOut + k] = wgIdxs[k];
					}
					partialStats[workgroupId.x * 2u] = wgMax[0];
					partialStats[workgroupId.x * 2u + 1u] = wgSumExp[0];
				}
			}
		`;

		const vocab_scores_topk_stage2_shader = `
			@group(0) @binding(0) var<storage, read> partialVals: array<f32>;
			@group(0) @binding(1) var<storage, read> partialIdxs: array<u32>;
			@group(0) @binding(2) var<storage, read> partialStats: array<f32>;
			@group(0) @binding(3) var<storage, read> rightEndIndexArr: array<u32>;
			@group(0) @binding(4) var<storage, read_write> indices: array<u32>;
			@group(0) @binding(5) var<storage, read_write> topKOut: array<u32>;

			var<workgroup> wgVals: array<f32, 320>;
			var<workgroup> wgIdxs: array<u32, 320>;
			var<workgroup> wgMax: array<f32, 64>;
			var<workgroup> wgSumExp: array<f32, 64>;

			@compute @workgroup_size(64)
			fn main(@builtin(local_invocation_index) tId: u32) {
				let base: u32 = tId * 5u;
				for (var k: u32 = 0u; k < 5u; k = k + 1u) {
					wgVals[base + k] = partialVals[base + k];
					wgIdxs[base + k] = partialIdxs[base + k];
				}
				wgMax[tId] = partialStats[tId * 2u];
				wgSumExp[tId] = partialStats[tId * 2u + 1u];
				workgroupBarrier();

				for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
					if (tId < stride) {
						let other: u32 = tId + stride;
						let aBase: u32 = tId * 5u;
						let bBase: u32 = other * 5u;
						var pa: u32 = 0u;
						var pb: u32 = 0u;
						var outV: array<f32, 5>;
						var outI: array<u32, 5>;
						for (var k: u32 = 0u; k < 5u; k = k + 1u) {
							let va: f32 = wgVals[aBase + pa];
							let vb: f32 = wgVals[bBase + pb];
							let ia: u32 = wgIdxs[aBase + pa];
							let ib: u32 = wgIdxs[bBase + pb];
							if (va > vb || (va == vb && ia <= ib)) {
								outV[k] = va;
								outI[k] = ia;
								pa = pa + 1u;
							} else {
								outV[k] = vb;
								outI[k] = ib;
								pb = pb + 1u;
							}
						}
						for (var k: u32 = 0u; k < 5u; k = k + 1u) {
							wgVals[aBase + k] = outV[k];
							wgIdxs[aBase + k] = outI[k];
						}

						let sA: f32 = wgSumExp[tId];
						let sB: f32 = wgSumExp[other];
						if (sA == 0.0f) {
							wgMax[tId] = wgMax[other];
							wgSumExp[tId] = sB;
						} else if (sB > 0.0f) {
							let mA: f32 = wgMax[tId];
							let mB: f32 = wgMax[other];
							let m: f32 = max(mA, mB);
							wgMax[tId] = m;
							wgSumExp[tId] = sA * exp(mA - m) + sB * exp(mB - m);
						}
					}
					workgroupBarrier();
				}

				if (tId == 0u) {
					let nextSlot: u32 = rightEndIndexArr[0] + 1u;
					indices[nextSlot] = wgIdxs[0];

					let gMax: f32 = wgMax[0];
					let invSum: f32 = select(0.0f, 1.0f / wgSumExp[0], wgSumExp[0] > 0.0f);
					let outBase: u32 = nextSlot * 10u;
					for (var k: u32 = 0u; k < 5u; k = k + 1u) {
						let valid: bool = k < ${vocabSize}u;
						let tokIdx: u32 = select(0u, wgIdxs[k], valid);
						let prob: f32 = select(0.0f, exp(wgVals[k] - gMax) * invSum, valid);
						topKOut[outBase + k] = tokIdx;
						topKOut[outBase + 5u + k] = bitcast<u32>(prob);
					}
				}
			}
		`;

		this.selectNextToken_WEBGPU = function(vocabScores) {
			return executeFastVocabMax(this, vocabScores.buffer, vocab_scores_max_shader);
		};

		this.selectTopKTokens_WEBGPU = function(vocabScores) {
			return executeFastVocabTopK(this, vocabScores.buffer, vocab_scores_topk_stage1_shader, vocab_scores_topk_stage2_shader);
		};

		this.setNewValuesKeys_WEBGPU = function(newTokenValues, newTokenKeys, tIndex) {
			return executeFastSetNewValuesKeys(this, newTokenValues.buffer, newTokenKeys.buffer, dimensions, set_new_values_keys_shader, tIndex);
		};

		const shaderCode_short_conv = `
			@group(0) @binding(0) var<storage, read_write> values_post_short_conv: array<f32>;
			@group(0) @binding(1) var<storage, read_write> keys_post_short_conv: array<f32>;
			@group(0) @binding(2) var<storage, read_write> queries_post_short_conv: array<f32>;	
			@group(0) @binding(3) var<storage, read> values: array<f32>;
			@group(0) @binding(4) var<storage, read> keys: array<f32>;
			@group(0) @binding(5) var<storage, read> queries: array<f32>;
			@group(0) @binding(6) var<storage, read> conv_weights: array<f32>;
			@group(0) @binding(7) var<storage, read> rightEndIndexArr: array<u32>;
		
			@compute @workgroup_size(32)
			fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
				let row = global_id.x;	
				if (row >= ${dimensions}u) {
					return;
				}

				let colIndex: u32 = rightEndIndexArr[0];
				let index: u32 = 3u + 4u * row;

				let value_row_conv_weight_offset: u32 = 4u * row;
				let value_w3: f32 = conv_weights[value_row_conv_weight_offset + 3u];
				let value_w2: f32 = conv_weights[value_row_conv_weight_offset + 2u];
				let value_w1: f32 = conv_weights[value_row_conv_weight_offset + 1u];
				let value_w0: f32 = conv_weights[value_row_conv_weight_offset];

				let key_row_conv_weight_offset: u32 = ${dimensions}u * 4u + 4u * row;
				let key_w3: f32 = conv_weights[key_row_conv_weight_offset + 3u];
				let key_w2: f32 = conv_weights[key_row_conv_weight_offset + 2u];
				let key_w1: f32 = conv_weights[key_row_conv_weight_offset + 1u];
				let key_w0: f32 = conv_weights[key_row_conv_weight_offset];
				
				let query_row_conv_weight_offset: u32 = ${dimensions}u * 8u + 4u * row;
				let query_w3: f32 = conv_weights[query_row_conv_weight_offset + 3u];
				let query_w2: f32 = conv_weights[query_row_conv_weight_offset + 2u];
				let query_w1: f32 = conv_weights[query_row_conv_weight_offset + 1u];
				let query_w0: f32 = conv_weights[query_row_conv_weight_offset];					

				var val_post_short_conv: f32 = value_w3 * values[index];
				var key_post_short_conv: f32 = key_w3 * keys[index];
				var query_post_short_conv: f32 = query_w3 * queries[index];

				if (colIndex >= 1u) {
					val_post_short_conv += value_w2 * values[index - 1u];
					key_post_short_conv += key_w2 * keys[index - 1u];		
					query_post_short_conv += query_w2 * queries[index - 1u];
				}
				if (colIndex >= 2u) {
					val_post_short_conv += value_w1 * values[index - 2u];
					key_post_short_conv += key_w1 * keys[index - 2u];		
					query_post_short_conv += query_w1 * queries[index - 2u];
				}
				if (colIndex >= 3u) {
					val_post_short_conv += value_w0 * values[index - 3u];
					key_post_short_conv += key_w0 * keys[index - 3u];		
					query_post_short_conv += query_w0 * queries[index - 3u];
				}
					
				// SiLU: x / (1 + exp(-x))
				values_post_short_conv[row] = val_post_short_conv / (1.0f + exp(-val_post_short_conv));
				keys_post_short_conv[row] = key_post_short_conv / (1.0f + exp(-key_post_short_conv));
				queries_post_short_conv[row] = query_post_short_conv / (1.0f + exp(-query_post_short_conv));
			}				
		`;

		const shaderCode_L2_sum = `
			@group(0) @binding(0) var<storage, read> xInputs: array<f32>;
			@group(0) @binding(1) var<storage, read_write> output: array<f32>;
			
			var<workgroup> sumArr: array<f32, 32>;

			@compute @workgroup_size(32)
			fn main(
				@builtin(workgroup_id) workgroupId: vec3<u32>,
				@builtin(local_invocation_index) tId: u32
			) {
				let headIndex = workgroupId.x;
				let headDim = ${headDim}u;
				let headOffset = headIndex * headDim;

				var sum = 0.0f;
				for (var i = headOffset + tId; i < headOffset + headDim; i+= 32u) {
					sum += (xInputs[i] * xInputs[i]);
				}

				sumArr[tId] = sum;
				workgroupBarrier(); 

				for (var reductionSize = 16u; reductionSize > 0u; reductionSize /= 2u) {
					if (tId < reductionSize) {
						sumArr[tId] = (sumArr[tId] + sumArr[tId + reductionSize]);
					}
					workgroupBarrier();
				}

				if (tId == 0u) {
					// let denominator = sqrt((sumArr[0] / f32(${headDim})) + 1e-8); - is this correct for RMS?
					output[headIndex] = sqrt(sumArr[0] + 1e-6);
				}
			}
		`;

		const shaderCode_L2_by_coord = `
			@group(0) @binding(0) var<storage, read> xInputs: array<f32>;
			@group(0) @binding(1) var<storage, read> l2SumByHead: array<f32>;
			@group(0) @binding(2) var<storage, read_write> output: array<f32>;

			@compute @workgroup_size(32)
			fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
				let row = global_id.x;
				if (row >= ${dimensions}u) {
					return;
				}
				
				let headIndex = row / ${headDim}u;
				output[row] = xInputs[row] / l2SumByHead[headIndex];					
			}
		`;

		const shaderCode_linear_state_machine = `
			@group(0) @binding(0) var<storage, read> value: array<f32>;
			@group(0) @binding(1) var<storage, read> key: array<f32>;
			@group(0) @binding(2) var<storage, read> alphas: array<f32>;
			@group(0) @binding(3) var<storage, read> betas: array<f32>;
			@group(0) @binding(4) var<storage, read_write> state_machine: array<f32>;

			@compute @workgroup_size(32)
			fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
				let index = global_id.x;

				let headDim: u32 = ${headDim}u;
				let stateSize: u32 = ${headDim}u * ${headDim}u;
				
				if (index >= (stateSize * ${heads}u)) {
					return;
				}
				
				let headIndex: u32 = index / stateSize;
				let headRelativeIndex: u32 = index - headIndex * stateSize;
				let headRelativeColIndex: u32 = headRelativeIndex / headDim;
				let headRelativeRowIndex: u32 = headRelativeIndex - headRelativeColIndex * headDim;

				// OLD: let gateActivationTokenIndex = L * headIndex + colIndex;
				// INSTEAD: on the AI side they would save the current activation to alpahs[headIndex], and betas[headIndex]

				// for token zero there's no state_machine but if it can be initialized to zero, then whatever in alphas[0] it would multiply 0 and won't change anything
				state_machine[index] *= alphas[headIndex];

				// beta * K * V^t (beta[0] exists properly)
				let headFirstRowOffset = headIndex * headDim;
				state_machine[index] += (betas[headIndex] * key[headFirstRowOffset + headRelativeRowIndex] * value[headFirstRowOffset + headRelativeColIndex]);
			}
		`;

		const shaderCode_matMul_headDim_headDim_x_headDim = `
			@group(0) @binding(0) var<storage, read> state_machine: array<f32>;
			@group(0) @binding(1) var<storage, read> query: array<f32>;
			@group(0) @binding(2) var<storage, read_write> output: array<f32>;
			
			@compute @workgroup_size(2, 32)
			fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
				let headIndex = global_id.x;
				let headRow = global_id.y;

				let heads = ${heads}u;
				let headDim = ${headDim}u;
				let stateSize = headDim * headDim;

				if (headIndex >= heads || headRow >= headDim) {
					return;
				}

				let outputHeadFirstRowOffset = headIndex * headDim;
				let outputIndex = outputHeadFirstRowOffset + headRow;

				let stateHeadOffset = headIndex * stateSize;
				// CRITICAL: S^t * Q (not untransposed S)
				let stateRowOffset = stateHeadOffset + headRow * headDim; // reaching the column which is row post transpose

				var sum: f32 = 0.0;
				for (var i: u32 = 0u; i < headDim; i = i + 1u) {
					// iterating over the col which is row post transpose
					sum = sum + state_machine[stateRowOffset + i] * query[outputHeadFirstRowOffset + i];
				}
				output[outputIndex] = sum;
			}
		`;

		const shaderCode_compute_alpha_beta_activations = `
			@group(0) @binding(0) var<storage, read> x: array<f32>;
			@group(0) @binding(1) var<storage, read> alpha_weights: array<f32>; // [attnHeads]
			@group(0) @binding(2) var<storage, read> beta_weights: array<f32>; // [attnHeads]
			@group(0) @binding(3) var<storage, read> alpha_to_gate_by_head_weights: array<f32>; // [attnHeads]
			@group(0) @binding(4) var<storage, read> alpha_to_gate_bias_by_head_weights: array<f32>; // [attnHeads]			
			@group(0) @binding(5) var<storage, read_write> alpha_activation: array<f32>; // [attnHeads]
			@group(0) @binding(6) var<storage, read_write> beta_activation: array<f32>; // [attnHeads]
			
			@compute @workgroup_size(32)
			fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
				// tCalcs.x_postRMS1_post_gamma: [dim] (actual), [dim, L] (across L)
				// laWeights.alpha_weights: [dim, attnHeads]
				// laWeights.beta_weights: [dim, attnHeads]

				let index = global_id.x;
				let doubleAttnHeadNum: u32 = 2 * ${heads}u;

				if (index >= doubleAttnHeadNum) {
					return;
				}

				let dim: u32 = ${dimensions}u;

				if (index < ${heads}u) {
					// x^t [L, dim] * weight [dim, attnHeads]
					let alpha_weights_offset: u32 = index * dim;

					var sum: f32 = 0.0f;
					for (var i: u32 = 0u; i < dim; i++) {
						sum += (x[i] * alpha_weights[alpha_weights_offset + i]);
					}

					let z: f32 = sum + alpha_to_gate_bias_by_head_weights[index];
					let sp: f32 = select(log(1.0f + exp(z)), z, z > 20.0f);
					alpha_activation[index] = exp(-exp(alpha_to_gate_by_head_weights[index]) * sp);
				}
				if (index >= ${heads}u && index < (2 * ${heads}u)) {
					let beta_weight_col = index - ${heads}u;
					let beta_weights_offset: u32 = beta_weight_col * dim;

					var sum: f32 = 0.0f;
					for (var i: u32 = 0u; i < dim; i++) {
						sum += (x[i] * beta_weights[beta_weights_offset + i]);
					}
					beta_activation[beta_weight_col] = 1.0f / (1.0f + exp(-sum));							
				}			
			}
		`;		

		// Moves the current token's raw V/K/Q projections into the short-conv windows: each
		// channel's 4 slots shift down by one and slot 3 takes the new value.
		const shaderCode_shift_linear_attention_windows = `
			@group(0) @binding(0) var<storage, read> newValues: array<f32>;
			@group(0) @binding(1) var<storage, read> newKeys: array<f32>;
			@group(0) @binding(2) var<storage, read> newQueries: array<f32>;
			@group(0) @binding(3) var<storage, read_write> valuesWindow: array<f32>;
			@group(0) @binding(4) var<storage, read_write> keysWindow: array<f32>;
			@group(0) @binding(5) var<storage, read_write> queriesWindow: array<f32>;

			@compute @workgroup_size(32)
			fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
				let row = global_id.x;
				if (row >= ${dimensions}u) {
					return;
				}

				let first = row * 4u;
				for (var slot = first; slot < first + 3u; slot++) {
					valuesWindow[slot] = valuesWindow[slot + 1u];
					keysWindow[slot] = keysWindow[slot + 1u];
					queriesWindow[slot] = queriesWindow[slot + 1u];
				}
				valuesWindow[first + 3u] = newValues[row];
				keysWindow[first + 3u] = newKeys[row];
				queriesWindow[first + 3u] = newQueries[row];
			}
		`;

		this.shiftLinearAttentionWindows_WEBGPU = function(values, keys, queries, tIndex) {
			return executeFastShiftLinearAttentionWindows(this, values.buffer, keys.buffer, queries.buffer, dimensions, shaderCode_shift_linear_attention_windows, tIndex);
		};

		this.shortConv_WEBGPU = function(convWeights, tIndex) {
			return executeFastShortConv(this, convWeights.buffer, dimensions, shaderCode_short_conv, tIndex);
		};

		this.L2NormByHead_WEBGPU = function(input, normsBuffer, outputBuffer) {
			return executeFastL2NormByHead(this, input.buffer, normsBuffer, outputBuffer, dimensions, heads, shaderCode_L2_sum, shaderCode_L2_by_coord);
		};

		this.linearAttentionGates_WEBGPU = function(input, linearAttentionWeights, tIndex) {
			return executeFastLinearAttentionGates(this, input.buffer, linearAttentionWeights, heads, shaderCode_compute_alpha_beta_activations, tIndex);
		};

		this.linearAttentionStateUpdate_WEBGPU = function(values, keys, tIndex) {
			return executeFastLinearAttentionStateUpdate(this, values.buffer, keys.buffer, heads, headDim, shaderCode_linear_state_machine, tIndex);
		};

		this.linearAttentionReadout_WEBGPU = function(queries, tIndex) {
			return executeFastLinearAttentionReadout(this, queries.buffer, heads, headDim, shaderCode_matMul_headDim_headDim_x_headDim, tIndex);
		};
	}

	// Uploads one layer's linear-attention weights (flat, as saved by the CUDA trainer).
	this.loadLinearAttentionWeights = (savedWeights, tIndex) => {
		const expectSize = (name, size) => {
			if (savedWeights[name].length !== size) {
				throw new Error(`Transformer ${tIndex} ${name} has ${savedWeights[name].length} values, expected ${size}; check NetworkMeta.dimensions / heads.`);
			}
		};
		expectSize('alphaWeights', heads * dimensions);
		expectSize('betaWeights', heads * dimensions);
		expectSize('alphaToGateByHead', heads);
		expectSize('alphaToGateBiasByHead', heads);
		['convValueWeights', 'convKeyWeights', 'convQueryWeights'].forEach((name) => expectSize(name, dimensions * 4));

		// The short-conv shader reads one buffer: value, key, then query weights (dimensions * 4 each).
		const convWeights = new Float32Array(3 * dimensions * 4);
		convWeights.set(savedWeights.convValueWeights, 0);
		convWeights.set(savedWeights.convKeyWeights, dimensions * 4);
		convWeights.set(savedWeights.convQueryWeights, 2 * dimensions * 4);

		return {
			alphaWeights: globalThis.uploadFastFloat32Buffer(this, savedWeights.alphaWeights),
			betaWeights: globalThis.uploadFastFloat32Buffer(this, savedWeights.betaWeights),
			alphaToGateByHead: globalThis.uploadFastFloat32Buffer(this, savedWeights.alphaToGateByHead),
			alphaToGateBiasByHead: globalThis.uploadFastFloat32Buffer(this, savedWeights.alphaToGateBiasByHead),
			convWeights: globalThis.uploadFastFloat32Buffer(this, convWeights),
		};
	}

	this.setTransformers = () => {	
		this.transformers = [];
		for (let tIndex = 0; tIndex < NetworkMeta.numTransformers; tIndex++) {
			this.transformers.push(new Transformer(tIndex, L));
			
			this.transformers[this.transformers.length - 1].queryWeights = this.load_dim_dim_weights_WEBGPU(GLOBAL_WEIGHTS[tIndex].queryWeights);
			if (NetworkMeta.CONFIG_QUERY_GATING) {
				this.transformers[this.transformers.length - 1].queryGateWeights = this.load_dim_dim_weights_WEBGPU(GLOBAL_WEIGHTS[tIndex].queryGateWeights);
			}

			this.transformers[this.transformers.length - 1].keyWeights = this.load_dim_dim_weights_WEBGPU(GLOBAL_WEIGHTS[tIndex].keyWeights);
			this.transformers[this.transformers.length - 1].valueWeights = this.load_dim_dim_weights_WEBGPU(GLOBAL_WEIGHTS[tIndex].valueWeights);
			
			this.transformers[this.transformers.length - 1].rmsGamma = this.load_rms_weights_WEBGPU(GLOBAL_WEIGHTS[tIndex].rmsGamma);
			this.transformers[this.transformers.length - 1].rmsGamma2 = this.load_rms_weights_WEBGPU(GLOBAL_WEIGHTS[tIndex].rmsGamma2);

			if (NetworkMeta.CONFIG_QK_RMS) {
				this.transformers[this.transformers.length - 1].rmsGammaKeys = this.load_rms_weights_WEBGPU(GLOBAL_WEIGHTS[tIndex].rmsGammaKeys);
				this.transformers[this.transformers.length - 1].rmsGammaQueries = this.load_rms_weights_WEBGPU(GLOBAL_WEIGHTS[tIndex].rmsGammaQueries);
			}
			
			this.transformers[this.transformers.length - 1].outputProjectionWeights = this.load_dim_dim_weights_WEBGPU(GLOBAL_WEIGHTS[tIndex].outputProjectionWeights);
			
			this.transformers[this.transformers.length - 1].feedForwardWeights1A = this.load_ffn1_weights_WEBGPU(GLOBAL_WEIGHTS[tIndex].feedForwardWeights1A);
			this.transformers[this.transformers.length - 1].feedForwardWeights1B = this.load_ffn1_weights_WEBGPU(GLOBAL_WEIGHTS[tIndex].feedForwardWeights1B);
			
			this.transformers[this.transformers.length - 1].feedForwardWeights2 = this.load_ffn2_weights_WEBGPU(GLOBAL_WEIGHTS[tIndex].feedForwardWeights2);

			if (GLOBAL_WEIGHTS[tIndex].linearAttention) {
				this.transformers[this.transformers.length - 1].linearAttention = this.loadLinearAttentionWeights(GLOBAL_WEIGHTS[tIndex].linearAttention, tIndex);
			}
		}
	}

	const dimensions = NetworkMeta.dimensions;
	const heads = NetworkMeta.heads;
	const headDim = NetworkMeta.dimensions / NetworkMeta.heads;
	let L = 256;
	this.tokenVals = tokenVal_GLOBAL;
	this.tokenValsRecord = {};
	for (let i = 0; i < this.tokenVals.length; i++) {
		this.tokenValsRecord[this.tokenVals[i]] = i;
	}
	this.tokenEmbeddings = tokenEmbeddings_GLOBAL;
	this.vocabSize = this.tokenEmbeddings.length;
	const vocabSize = this.vocabSize;

	this.nextInferenceIndex = undefined;
	this.activeTokenIndices = null;
	this.activeTokenCount = 0;
	this.topK = 1; // 1 = fastest argmax shader; 2..5 = parallel GPU top-5 post-softmax shader

	this.setTopK = (k) => {
		const parsed = Math.floor(Number(k));
		this.topK = Number.isFinite(parsed) ? Math.max(1, Math.min(5, parsed)) : 1;
		return this.topK;
	}

	this.setupInference = (sequenceLength) => {
		L = sequenceLength;
		this.nextInferenceIndex = undefined;
		this.activeTokenIndices = null;
		this.activeTokenCount = 0;
		this.setShaders();
		this.setTransformers();

		this.tokenEmbeddings = this.load_token_embeddings_WEBGPU(this.tokenEmbeddings);
		this.rmsGamma3 = this.load_rms_weights_WEBGPU(rmsGamma3_GLOBAL);

		globalThis.initFastTransformerBuffers(this, dimensions, heads, L, NetworkMeta.ffnDim, NetworkMeta.numTransformers, vocabSize, {
			isLinearByTransformer: this.transformers.map((transformer) => Boolean(transformer.linearAttention)),
			useRoPE: NetworkMeta.CONFIG_ROPE !== false,
			useQkRms: Boolean(NetworkMeta.CONFIG_QK_RMS),
		});
	}

	this.invalidateLiveGenerationState = () => {
		this.nextInferenceIndex = undefined;
		this.activeTokenIndices = null;
		this.activeTokenCount = 0;
	}

	this.encodeTokenBatch = (firstIndex, tokenCount, selectNextToken, topK = 1) => {
		if (tokenCount <= 0) {
			return;
		}

		globalThis.commandEncoder = this.webgpuDevice.createCommandEncoder();
		globalThis.passEncoder = commandEncoder.beginComputePass();

		for (let tokenOffset = 0; tokenOffset < tokenCount; tokenOffset++) {
			globalThis.setFastInferencePosition(this, firstIndex + tokenOffset);
			this.inputTokenEmbeddings = this.setInputTokenEmbeddings_WEBGPU(this.tokenEmbeddings);
			this.transformToGetNextToken(selectNextToken, topK);
		}

		globalThis.passEncoder.end();
		this.webgpuDevice.queue.submit([globalThis.commandEncoder.finish()]);
	}

	this.beginGeneration = (queryArr, options = {}) => {
		if (!Array.isArray(queryArr) || queryArr.length === 0) {
			throw new Error('Fast inference requires at least one context token.');
		}

		const contextLength = Math.min(queryArr.length, L);
		const requestedIndices = new Uint32Array(contextLength);
		for (let tokenIndex = 0; tokenIndex < contextLength; tokenIndex++) {
			const vocabIndex = this.tokenValsRecord[queryArr[tokenIndex]];
			if (vocabIndex === undefined) {
				throw new Error(`Context token at position ${tokenIndex} is not in the vocabulary.`);
			}
			requestedIndices[tokenIndex] = vocabIndex;
		}

		const targetPrefillCount = contextLength - 1;
		const forceReset = Boolean(options && options.forceReset);

		// Reuse live GPU caches (K/V caches, linear-attention S states, and short-conv
		// V/K/Q windows) whenever the already-encoded prefix [0 .. encodedCount - 1]
		// matches the requested sequence and hasn't been truncated or edited.
		const encodedCount = Number.isInteger(this.nextInferenceIndex) ? this.nextInferenceIndex : -1;
		let canReuseLiveCache = false;
		if (
			!forceReset &&
			this.activeTokenIndices &&
			encodedCount >= 0 &&
			encodedCount <= targetPrefillCount &&
			this.activeTokenCount >= encodedCount
		) {
			canReuseLiveCache = true;
			for (let i = 0; i < encodedCount; i++) {
				if (this.activeTokenIndices[i] !== requestedIndices[i]) {
					canReuseLiveCache = false;
					break;
				}
			}
		}

		if (canReuseLiveCache) {
			let tailMatches = this.activeTokenCount >= contextLength;
			if (tailMatches) {
				for (let i = encodedCount; i < contextLength; i++) {
					if (this.activeTokenIndices[i] !== requestedIndices[i]) {
						tailMatches = false;
						break;
					}
				}
			}

			if (!tailMatches) {
				const tailSlice = requestedIndices.subarray(encodedCount, contextLength);
				globalThis.writeFastTokenIndexSlice(this, encodedCount, tailSlice);
				this.activeTokenIndices.set(tailSlice, encodedCount);
			}
			this.activeTokenCount = contextLength;

			// Encode only any not-yet-cached tokens [encodedCount .. targetPrefillCount - 1].
			// On a normal stop-and-continue, encodedCount === targetPrefillCount (0 tokens prefilled).
			const deltaCount = targetPrefillCount - encodedCount;
			const prefillBatchSize = 16;
			for (let firstIndex = encodedCount; firstIndex < targetPrefillCount; firstIndex += prefillBatchSize) {
				this.encodeTokenBatch(firstIndex, Math.min(prefillBatchSize, targetPrefillCount - firstIndex), false);
			}

			this.nextInferenceIndex = targetPrefillCount;
			console.log(
				`Reused live GPU cache (K/V + linear S + short-conv) through position ${encodedCount - 1}; ` +
				`prefilled ${deltaCount} token(s), resuming at index ${this.nextInferenceIndex}.`
			);
			return contextLength;
		}

		const tokenIndices = new Uint32Array(L + 1);
		tokenIndices.set(requestedIndices, 0);

		globalThis.initializeFastTokenIndices(this, tokenIndices);
		globalThis.clearFastLinearAttentionStates(this);

		// Fill K/V cache, linear state S, and short-conv windows for every context token
		// except the last. The last context token is the first input processed by generateTokenBatch().
		const prefillBatchSize = 16;
		for (let firstIndex = 0; firstIndex < targetPrefillCount; firstIndex += prefillBatchSize) {
			this.encodeTokenBatch(firstIndex, Math.min(prefillBatchSize, targetPrefillCount - firstIndex), false);
		}

		this.activeTokenIndices = tokenIndices;
		this.activeTokenCount = contextLength;
		this.nextInferenceIndex = targetPrefillCount;
		return contextLength;
	}

	// Async, stoppable version of beginGeneration(): prefills in chunks and advances
	// nextInferenceIndex after each completed GPU chunk. Stopping mid-prefill leaves a
	// valid live cache (K/V + linear state S + short-conv windows) up to nextInferenceIndex,
	// so resuming later continues from that exact stop point (before, at, or after an edit).
	this.prepareGeneration = async (queryArr, options = {}) => {
		if (!Array.isArray(queryArr) || queryArr.length === 0) {
			throw new Error('Fast inference requires at least one context token.');
		}

		const contextLength = Math.min(queryArr.length, L);
		const requestedIndices = new Uint32Array(contextLength);
		for (let tokenIndex = 0; tokenIndex < contextLength; tokenIndex++) {
			const vocabIndex = this.tokenValsRecord[queryArr[tokenIndex]];
			if (vocabIndex === undefined) {
				throw new Error(`Context token at position ${tokenIndex} is not in the vocabulary.`);
			}
			requestedIndices[tokenIndex] = vocabIndex;
		}

		const targetPrefillCount = contextLength - 1;
		const forceReset = Boolean(options && options.forceReset);
		const shouldStop = options && typeof options.shouldStop === 'function' ? options.shouldStop : null;
		const onPrefillProgress = options && typeof options.onPrefillProgress === 'function' ? options.onPrefillProgress : null;
		const prefillBatchSize = 16;

		const encodedCount = Number.isInteger(this.nextInferenceIndex) ? this.nextInferenceIndex : -1;
		let canReuseLiveCache = false;
		if (
			!forceReset &&
			this.activeTokenIndices &&
			encodedCount >= 0 &&
			encodedCount <= targetPrefillCount &&
			this.activeTokenCount >= encodedCount
		) {
			canReuseLiveCache = true;
			for (let i = 0; i < encodedCount; i++) {
				if (this.activeTokenIndices[i] !== requestedIndices[i]) {
					canReuseLiveCache = false;
					break;
				}
			}
		}

		let startPrefillIndex = 0;
		if (canReuseLiveCache) {
			let tailMatches = this.activeTokenCount >= contextLength;
			if (tailMatches) {
				for (let i = encodedCount; i < contextLength; i++) {
					if (this.activeTokenIndices[i] !== requestedIndices[i]) {
						tailMatches = false;
						break;
					}
				}
			}

			if (!tailMatches) {
				const tailSlice = requestedIndices.subarray(encodedCount, contextLength);
				globalThis.writeFastTokenIndexSlice(this, encodedCount, tailSlice);
				this.activeTokenIndices.set(tailSlice, encodedCount);
			}
			this.activeTokenCount = contextLength;
			startPrefillIndex = encodedCount;
		} else {
			// Fresh prefill from index 0: requestedIndices already places any manually replaced
			// token at its exact slot, and selectNextToken=false keeps that slot intact until
			// decoding begins at targetPrefillCount.
			const tokenIndices = new Uint32Array(L + 1);
			tokenIndices.set(requestedIndices, 0);

			globalThis.initializeFastTokenIndices(this, tokenIndices);
			globalThis.clearFastLinearAttentionStates(this);

			this.activeTokenIndices = tokenIndices;
			this.activeTokenCount = contextLength;
			this.nextInferenceIndex = 0;
			startPrefillIndex = 0;
		}

		const totalToPrefill = targetPrefillCount - startPrefillIndex;
		for (let firstIndex = startPrefillIndex; firstIndex < targetPrefillCount; firstIndex += prefillBatchSize) {
			if (shouldStop && shouldStop()) {
				console.log(
					`Prefill paused at position ${this.nextInferenceIndex} / ${targetPrefillCount}; live cache preserved.`
				);
				return {
					contextLength,
					stopped: true,
					prefilled: this.nextInferenceIndex - startPrefillIndex,
				};
			}

			const chunkCount = Math.min(prefillBatchSize, targetPrefillCount - firstIndex);
			this.encodeTokenBatch(firstIndex, chunkCount, false);
			if (this.webgpuDevice && this.webgpuDevice.queue && typeof this.webgpuDevice.queue.onSubmittedWorkDone === 'function') {
				await this.webgpuDevice.queue.onSubmittedWorkDone();
			}
			this.nextInferenceIndex = firstIndex + chunkCount;

			if (onPrefillProgress) {
				onPrefillProgress(this.nextInferenceIndex, targetPrefillCount);
			}
		}

		this.nextInferenceIndex = targetPrefillCount;
		if (startPrefillIndex > 0) {
			console.log(
				`Reused live GPU cache (K/V + linear S + short-conv) through position ${startPrefillIndex - 1}; ` +
				`prefilled ${totalToPrefill} token(s), resuming at index ${this.nextInferenceIndex}.`
			);
		} else {
			console.log(`Fresh prefill of ${totalToPrefill} token(s); decoding from index ${this.nextInferenceIndex}.`);
		}
		return {
			contextLength,
			stopped: false,
			prefilled: totalToPrefill,
		};
	}

	this.hasMoreTokens = () => this.nextInferenceIndex < L;

	this.generateTokenBatchDetailed = async (requestedTokenCount = 5) => {
		if (!Number.isInteger(this.nextInferenceIndex)) {
			throw new Error('Call beginGeneration() before generateTokenBatch().');
		}

		const tokenCount = Math.min(requestedTokenCount, L - this.nextInferenceIndex);
		if (tokenCount <= 0) {
			return { tokenIndices: new Uint32Array(), topKByToken: null };
		}

		const batchTopK = this.topK;
		const startPosition = this.nextInferenceIndex;
		const readbackStartIndex = startPosition + 1;
		this.encodeTokenBatch(startPosition, tokenCount, true, batchTopK);

		try {
			let newTokenIndices;
			let topKByToken = null;
			if (batchTopK > 1) {
				const topKResult = await globalThis.readFastTopKRange(this, readbackStartIndex, tokenCount, batchTopK);
				newTokenIndices = topKResult.tokenIndices;
				topKByToken = topKResult.topKByToken;
			} else {
				newTokenIndices = await globalThis.readFastTokenIndexRange(this, readbackStartIndex, tokenCount);
			}

			this.nextInferenceIndex = startPosition + tokenCount;
			if (this.activeTokenIndices) {
				for (let i = 0; i < newTokenIndices.length; i++) {
					this.activeTokenIndices[readbackStartIndex + i] = newTokenIndices[i];
				}
				this.activeTokenCount = readbackStartIndex + newTokenIndices.length;
			}
			return { tokenIndices: newTokenIndices, topKByToken };
		} catch (error) {
			this.invalidateLiveGenerationState();
			throw error;
		}
	}

	this.generateTokenBatch = async (requestedTokenCount = 5) => {
		const { tokenIndices } = await this.generateTokenBatchDetailed(requestedTokenCount);
		return tokenIndices;
	}

	this.transformToGetNextToken = (selectNextToken, topK = 1) => {
		let nextTransformerInput = this.inputTokenEmbeddings;

		for (let tIndex = NetworkMeta.numTransformers - 1; tIndex >= 0; tIndex--) {
			nextTransformerInput = this.transformers[tIndex].applyTransformChainToInputs(nextTransformerInput);
		}

		if (selectNextToken) {
			const transforStackOutputPostRMS3 = this.transformers[0].RMSNorm(nextTransformerInput, this.rmsGamma3, lmNetwork.preBuffers.rms3Sum, lmNetwork.preBuffers.rms3);
			const logitScores = this.matMul_vocab_WEBGPU(this.tokenEmbeddings, transforStackOutputPostRMS3);
			if (topK > 1) {
				this.selectTopKTokens_WEBGPU(logitScores);
			} else {
				this.selectNextToken_WEBGPU(logitScores);
			}
		}
	}
}
