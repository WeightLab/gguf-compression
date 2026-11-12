#define GQZ_CA_UW(t) ((t) == GGML_TYPE_Q4_K ? 2 : ((t) == GGML_TYPE_Q5_K ? 4 : ((t) == GGML_TYPE_Q6_K ? 4 : ((t) == GGML_TYPE_Q8_0 ? 1 : ((t) == GGML_TYPE_IQ4_XS ? 4 : 0)))))
#define GQZ_CA_UR(t) ((t) == GGML_TYPE_Q4_K ? 1 : ((t) == GGML_TYPE_Q5_K ? 1 : ((t) == GGML_TYPE_Q6_K ? 1 : ((t) == GGML_TYPE_Q8_0 ? 1 : ((t) == GGML_TYPE_IQ4_XS ? 1 : 0)))))
#define GQZ_CA_FW(t) ((t) == GGML_TYPE_Q4_K ? 4 : ((t) == GGML_TYPE_Q5_K ? 4 : ((t) == GGML_TYPE_Q6_K ? 4 : ((t) == GGML_TYPE_Q8_0 ? 4 : ((t) == GGML_TYPE_IQ4_XS ? 4 : 0)))))
#define GQZ_CA_FR(t) ((t) == GGML_TYPE_Q4_K ? 1 : ((t) == GGML_TYPE_Q5_K ? 1 : ((t) == GGML_TYPE_Q6_K ? 1 : ((t) == GGML_TYPE_Q8_0 ? 1 : ((t) == GGML_TYPE_IQ4_XS ? 1 : 0)))))
