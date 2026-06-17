package com.bankml.client.service;

import com.bankml.client.dto.CreditPredictionResponse;
import com.bankml.client.dto.CreditRequestPayload;
import com.bankml.client.entity.CreditAssessment;
import com.bankml.client.entity.Customer;
import com.bankml.client.repository.CreditAssessmentRepository;
import com.bankml.client.repository.CustomerRepository;
import java.time.LocalDateTime;
import java.util.List;
import lombok.RequiredArgsConstructor;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpHeaders;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.retry.annotation.Backoff;
import org.springframework.retry.annotation.Recover;
import org.springframework.retry.annotation.Retryable;
import org.springframework.stereotype.Service;
import org.springframework.web.client.RestClientException;
import org.springframework.web.client.RestTemplate;

@Service
@RequiredArgsConstructor
public class CreditAssessmentService {

    private final CustomerRepository customerRepository;
    private final CreditAssessmentRepository creditAssessmentRepository;
    private final RestTemplate restTemplate;

    @Value("${ml.service.base-url}")
    private String mlServiceBaseUrl;

    @Retryable(
            retryFor = RestClientException.class,
            maxAttemptsExpression = "${ml.service.max-attempts:3}",
            backoff = @Backoff(delayExpression = "${ml.service.backoff-ms:500}"))
    public CreditAssessment assessCustomer(Long customerId) {
        Customer customer = customerRepository.findById(customerId)
                .orElseThrow(() -> new IllegalArgumentException("Customer not found: " + customerId));

        CreditRequestPayload payload = CreditRequestPayload.builder()
                .customerId("CUST_" + customer.getId())
                .age(customer.getAge())
                .income(customer.getIncome())
                .employmentYears(customer.getEmploymentYears())
                .creditHistoryMonths(customer.getCreditHistoryMonths())
                .numExistingLoans(customer.getNumExistingLoans())
                .loanAmount(customer.getLoanAmount())
                .loanPurpose(customer.getLoanPurpose())
                .educationLevel(customer.getEducationLevel())
                .maritalStatus(customer.getMaritalStatus())
                .housingType(customer.getHousingType())
                .debtToIncomeRatio(customer.getDebtToIncomeRatio())
                .numLatePayments(customer.getNumLatePayments())
                .numCreditInquiries(customer.getNumCreditInquiries())
                .build();

        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.APPLICATION_JSON);
        HttpEntity<CreditRequestPayload> requestEntity = new HttpEntity<>(payload, headers);

        ResponseEntity<CreditPredictionResponse> response = restTemplate.postForEntity(
                mlServiceBaseUrl + "/predict/credit",
                requestEntity,
                CreditPredictionResponse.class);

        CreditPredictionResponse body = response.getBody();
        if (body == null) {
            throw new RestClientException("Empty response from ML credit endpoint");
        }

        CreditAssessment assessment = CreditAssessment.builder()
                .customerId(customerId)
                .defaultProbability(body.getDefaultProbability())
                .riskLevel(body.getRiskLevel())
                .willDefault(body.getWillDefault())
                .requestId(body.getRequestId())
                .assessedAt(LocalDateTime.now())
                .build();

        return creditAssessmentRepository.save(assessment);
    }

    @Recover
    public CreditAssessment recover(RestClientException ex, Long customerId) {
        throw new IllegalStateException("ML assessment failed after retries for customer: " + customerId, ex);
    }

    public List<CreditAssessment> getAssessmentsByCustomerId(Long customerId) {
        return creditAssessmentRepository.findByCustomerIdOrderByAssessedAtDesc(customerId);
    }
}
