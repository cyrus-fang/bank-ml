package com.bankml.client.dto;

import com.fasterxml.jackson.annotation.JsonProperty;
import java.math.BigDecimal;
import lombok.Data;

@Data
public class CreditPredictionResponse {

    @JsonProperty("request_id")
    private String requestId;

    @JsonProperty("default_probability")
    private BigDecimal defaultProbability;

    @JsonProperty("risk_level")
    private String riskLevel;

    @JsonProperty("will_default")
    private Boolean willDefault;

    @JsonProperty("threshold")
    private BigDecimal threshold;

    @JsonProperty("latency_ms")
    private BigDecimal latencyMs;
}
