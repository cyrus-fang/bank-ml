package com.bankml.client.dto;

import com.fasterxml.jackson.annotation.JsonProperty;
import java.math.BigDecimal;
import lombok.Builder;
import lombok.Data;

@Data
@Builder
public class CreditRequestPayload {

    @JsonProperty("customer_id")
    private String customerId;

    private Integer age;

    private BigDecimal income;

    @JsonProperty("employment_years")
    private Integer employmentYears;

    @JsonProperty("credit_history_months")
    private Integer creditHistoryMonths;

    @JsonProperty("num_existing_loans")
    private Integer numExistingLoans;

    @JsonProperty("loan_amount")
    private BigDecimal loanAmount;

    @JsonProperty("loan_purpose")
    private String loanPurpose;

    @JsonProperty("education_level")
    private String educationLevel;

    @JsonProperty("marital_status")
    private String maritalStatus;

    @JsonProperty("housing_type")
    private String housingType;

    @JsonProperty("debt_to_income_ratio")
    private BigDecimal debtToIncomeRatio;

    @JsonProperty("num_late_payments")
    private Integer numLatePayments;

    @JsonProperty("num_credit_inquiries")
    private Integer numCreditInquiries;
}
