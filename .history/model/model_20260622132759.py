from transformers import PretrainedConfig
import torch
import torch.nn as nn

class MokioMindConfig(PretrainedConfig):
    model_type = "mokiomind"

    def __init__(
        self,
        dropout: float = 0.0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        hidden_act: str = "silu",
        hidden_size: int = 512,
        intermediate_size: int = None,
        max_position_embeddings: int = 32768,
        num_attention_heads: int = 8,
        num_hidden_layers: int = 8,
        num_key_value_heads: int = 2,
        vocab_size: int = 6400,
        rms_norm_eps: float = 1e-05,
        rope_theta: int = 1000000,
        inference_rope_scaling: bool = False,
        flash_attention: bool = True,
        ############ MoE ############
        use_moe: bool = False,
        num_experts_per_tok: int = 2,
        n_routed_experts: int = 4,
        n_shared_experts: int = 1,
        scoring_func: str = "softmax",
        aux_loss_alpha: float = 0.01,
        seq_aux: bool = True,
        norm_topk_prob: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.dropout = dropout
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.hidden_act = hidden_act
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = num_hidden_layers
        self.num_key_value_heads = num_key_value_heads
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.inference_rope_scaling = inference_rope_scaling
        self.flash_attention = flash_attention
        self.use_moe = use_moe
        self.num_experts_per_tok = num_experts_per_tok
        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts
        self.seq_aux = seq_aux
        self.norm_topk_prob = norm_topk_prob
        self.aux_loss_alpha = aux_loss_alpha
        self.scoring_func = scoring_func

        self.rope_scaling = (
            {
                "beta_fast": 32,
                "beta_slow": 1,
                "factor": 16,
                "original_max_position_embeddings": 2048,
                "attention_factor": 1.0,
                "type": "yarn",
            }
            if self.inference_rope_scaling
            else None
        )
import torch
import math
import torch.nn as nn
from torch.nn import init
from typing import Optional, Tuple, List, Union
import torch.nn.functional as F
from transformers.activations import ACT2FN
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import CausalLMOutputWithPast
#继承nn.Moudle类
class RMSNorm(nn.Module):

#_init_ 初始化
    def _init_(self,dim:int,eps:float=1e-5):
        #调用父类的初试化，继承让子类拥有父类的代码，但不会自动执行父类的初始化代码。
        super().__init__()
        self.dim = dim
        self.eps=eps
        self.weight=nn.Parameter(torch.ones(dim))
    
#norm
    def _norm(self,x):
        return torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+self.eps)
    def forward(self,x):
        return self.weight*self._norm(x.float()).type_as(x)*x
    
def precompute_freqs(
    dim: int,
    end: int = int(32 * 1024),
    rope_base: float = 1e6,
    rope_scaling: Optional[dict] = None,
):
    #初始化rope频率:1/rope_base^(2i/d)，freqs是d/2
    freqs,attn_factor=(1.0/(rope_base**(torch.arange(0,dim,2).float()/dim)),1.0)

    if rope_scaling is not None:
        # 2. 从配置字典中提取 YaRN 的超参数
        # orig_max: 模型预训练时的原始最大长度（例如 Llama-2 是 2048 或 4096）
        # factor: 要扩展的倍数 s (比如从 2k 扩展到 32k，factor 就是 16)
        # beta_fast (对应论文中的 β): 高频边界，波长比例大于此值的维度不缩放
        # beta_slow (对应论文中的 α): 低频边界，波长比例小于此值的维度全量缩放
        # attn_factor: 注意力温度补偿，由于距离拉长导致注意力分布发散（变平缓），需要乘上一个系数让注意力重新“聚焦”
        orig_max, factor, beta_fast, beta_slow, attn_factor = (
            rope_scaling.get("original_max_position_embeddings", 2048),
            rope_scaling.get("factor", 16),
            rope_scaling.get("beta_fast", 32.0),
            rope_scaling.get("beta_slow", 1.0),
            rope_scaling.get("attention_factor", 1.0),
        )
        #当推理的长度大于原始训练长度时，才应用缩放。
        if end > orig_max:
            #反解高中低频阈值
            inv_dim = lambda b : dim*(math.log(orig_max/(2*b*math.pi)))/(2*math.log(rope_base))
            # 4. 计算高频区和低频区的维度切分点
            # low: 不需要缩放的高频部分的最高索引
            # high: 需要完全缩放的低频部分的最低索引
            low , high =(max(0,math.floor(inv_dim(beta_fast))),min(dim//2-1,math.ceil(inv_dim(beta_slow)))
                         )
            #求出1-gamma，inv_dim 把 α、β 两个转数门槛反解成维度编号 low、high,然后让斜坡直接对维度编号 i 线性
            ramp = torch.clamp(
                (torch.arange(dim // 2, device=freqs.device).float() - low)
                / max(high - low, 0.001),
                0,
                1,
            )
            freqs=freqs*(1-ramp+ramp/factor)
        
    # 7. 根据目标长度 end，生成位置索引向量 t
    t = torch.arange(end, device=freqs.device)

    # 8. 计算外积：将位置 t 与处理好的频率 freqs 相乘，得到每个位置的旋转角度 θ
    freqs = torch.outer(t, freqs).float()

    # 9. 计算 Cos 和 Sin，并应用注意力补偿系数 (attn_factor)
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor
    return freqs_cos, freqs_sin

def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    def rotate_half(x):
        #-x[..., x.shape[-1] // 2 :]取出x的后半段端，并且乘以一个-号
        #x.shape[-1]取最后一个维度
        return torch.cat(
            (-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1 
        )
    #注意这里是逐元素的乘法

    q_embed = (q * cos.unsqueeze(unsqueeze_dim)) + (
        rotate_half(q) * sin.unsqueeze(unsqueeze_dim)
    )
    k_embed = (k * cos.unsqueeze(unsqueeze_dim)) + (
        rotate_half(k) * sin.unsqueeze(unsqueeze_dim)
    )
    return q_embed, k_embed
# bs:bitch size
# slen ：序列长度，即样本有多少个token
# num_key_value k，v的头数，GQA里为2
# head_dim :每个注意头维度
#每组k，v被n_rep个Q共享
#把较少的 K/V head 复制扩展，变成和 Q head 一样多，因此GQA不省计算(FLOPs)
def repeat_kv(x:torch.Tensor,n_rep:int)-> torch.Tensor:
    bs,slen ,num_key_value,head_dim= x.shape
    if n_rep ==1:
        return x
    return x[:,:,:,None,:].expand(bs,slen,num_key_value,n_rep,head_dim).reshape(bs,slen,num_key_value*n_rep,head_dim)


class Attention(nn.Module):
    def __init__(self, args:MokioMindConfig):
        super().__init__()

        self.num_key_value_heads = (
            args.num_attention_heads
            if args.num_key_value_heads is None
            else args.num_key_value_heads
        )
        #不能整除，程序直接报错

        assert args.num_attention_heads % self.num_key_value_heads == 0

        self.n_local_heads = args.num_attention_heads
        self.n_local_kv_heads = self.num_key_value_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = args.hidden_size // args.num_attention_heads
# q_proj / k_proj / v_proj 这三个 nn.Linear 就是标准 Transformer 公式里的 $W_Q, W_K, W_V$ 投影矩阵
        self.q_proj = nn.Linear(
            args.hidden_size, args.num_attention_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            args.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            args.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            args.num_attention_heads * self.head_dim, args.hidden_size, bias=False
        )
        #为多头注意力的wo矩阵

        self.attn_dropout = nn.Dropout(args.dropout)
        self.resid_dropout = nn.Dropout(args.dropout)
        self.dropout = args.dropout
        self.flash = (
            hasattr(torch.nn.functional, "scaled_dot_product_attention")
            and args.flash_attention
        )
    #投影，计算qkv
    #输入拆分成多个头
    #
    def forward(
        self,
        x: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,#前面的k和v
        use_cache=False,
        attention_mask: Optional[torch.Tensor] = None,
    )->torch.Tensor:
        bsz,seq_len,_ = x.shape
        xq,xk,xv =self.q_proj(x),self.k_proj(x),self.v_proj(x)
        #local head为8,kv_head=2
        xq=xq.view(bsz,seq_len,self.n_local_heads,self.head_dim)
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        cos,sin = position_embeddings
        #对qk进行rope
        xq, xk =apply_rotary_pos_emb(xq,xk,cos,sin)
        #对于k，v使用repeat
        if past_key_value is not None:
            xk = torch.cat(past_key_value[0],xk,dim=1)
            xv = torch.cat(past_key_value[1],xk ,dim = 1)
        past_kv = (xk,xv) if use_cache else None

        xq,xk,xv=(
            
            xq.transpose(1,2),
            #交换后，x.shape(bsz,n_local_head,seq_len,head_dim), 计算后两个维度
            repeat_kv(xk,self.n_rep).transpose(1,2),
            repeat_kv(xv,self.n_rep).transpose(1,2),
        )
        if (
            self.flash
            and (seq_len > 1)
            and (past_key_value is None)
            and (attention_mask is None or torch.all(attention_mask == 1))
        ):
            output = F.scaled_dot_product_attention(
                xq,
                xk,
                xv,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
        else:
# scores 形状是 (bsz, n_heads, seq_len_q, seq_len_k)，关键看后两维这个方阵：

# - 行 i = 第 i 个 query token（"我现在在算哪个词"）
# - 列 j = 第 j 个 key token（"我去看哪个词"）
# - scores[i][j] = token i 对 token j 的注意力分数
# 在 PyTorch 里，对高维度张量做矩阵乘法时，只对最后两个维度进行操作,xq:  (..., seq_len,  head_dim)
            scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores += torch.triu(torch.full((seq_len,seq_len), float("-inf"), device=scores.device),diagonal=1)
            #加上padding mask.attention_mask.shape = [batch_size, seq_len]
# 例如 batch 里两句话长度不同：
# 样本1: 我 喜欢 学习 PyTorch
# 样本2: 我 喜欢 <pad> <pad>
# attention_mask 是：
# attention_mask = torch.tensor([
#     [1, 1, 1, 1],
#     [1, 1, 0, 0],
# ])
            if attention_mask is  not None:
                extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
                extended_attention_mask = (1.0-extended_attention_mask) * -1e9
                scores +=extended_attention_mask
            scores = F.softmax(scores.float(),dim =-1).type_as(xq)
            scores = self.attn_dropout(scores)
            output = scores @ xv
            
            #把多头合并,(bsz, 8, seq_len, head_dim)  →  (bsz, seq_len, 8, head_dim),
            #然后把后两维度压缩成一维度
        output = output.transpose(1,2).reshape(bsz,seq_len, -1)
        output = self.resid_dropout(self.o_proj(output))
        return output, past_kv
class FeedForward(nn.Module):
    def __init__(self, args:MokioMindConfig):
        super().__init__()
        if args.intermediate_size is None:
            intermediate_size = int(args.hidden_size*8/3)
            args.intermediate_size = 64*((intermediate_size+64-1)//64)
        self.up_proj=nn.Linear(args.hidden_size,args.intermediate_size,bias=False)
        self.down_proj = nn.Linear(args.intermediate_size,args.hidden_size,bias= False)
        self.gate_proj = nn.Linear(args.hidden_size,args.intermediate_size,bias = False)
        self.dropout = nn.Dropout(args.dropout)
        self.act_fn = ACT2FN[args.hidden_act]

    def forward(self,x):
        gated = self.up_proj(x)*self.act_fn(self.gate_proj)
        return  self.dropout(self.down_proj(gated))

class MokioMindBlock(nn.Module):
    def __init__(self, layer_id: int, config: MokioMindConfig):
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.self_attention = Attention(config)

        self.layer_id = layer_id
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.mlp = (
            FeedForward(config)
            if not config.use_moe
            else MoEFeedForward(config)  # ！修正：原MoEFeedForaward拼写错误
        )
# # Pre-norm(Llama / 你这份代码)
# x = x + Attention(Norm(x))
# x = x + MLP(Norm(x))
    def forward(
        self,
        hidden_states,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache=False,
        attention_mask: Optional[torch.Tensor] = None,
    ):
        res = hidden_states

        hidden_states, present_key_value = self.self_attention(
            self.input_layernorm(hidden_states),  # pre-norm
            position_embeddings,
            past_key_value,
            use_cache,
            attention_mask,
        )

        hidden_states = res + hidden_states

        hidden_states = hidden_states + self.mlp(
            self.post_attention_layernorm(hidden_states)
        )
        return hidden_states, present_key_value




        
        






        
        
        
        




        


     





