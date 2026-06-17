package com.bankml.client.entity;

import jakarta.persistence.Entity;
import jakarta.persistence.GeneratedValue;
import jakarta.persistence.GenerationType;
import jakarta.persistence.Id;
import jakarta.persistence.Table;
import java.math.BigDecimal;
import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;

@Data
@Builder
@NoArgsConstructor
@AllArgsConstructor
@Entity
@Table(name = "customers")
public class Customer {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    private String name;

    private Integer age;

    private BigDecimal income;

    private Integer employmentYears;

    private Integer creditHistoryMonths;

    private Integer numExistingLoans;

    private BigDecimal loanAmount;

    private String loanPurpose;

    private String educationLevel;

    private String maritalStatus;

    private String housingType;

    private BigDecimal debtToIncomeRatio;

    private Integer numLatePayments;

    private Integer numCreditInquiries;
}
