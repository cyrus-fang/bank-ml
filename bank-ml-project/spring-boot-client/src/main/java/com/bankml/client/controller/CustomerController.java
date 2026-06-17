package com.bankml.client.controller;

import com.bankml.client.entity.CreditAssessment;
import com.bankml.client.entity.Customer;
import com.bankml.client.repository.CustomerRepository;
import com.bankml.client.service.CreditAssessmentService;
import java.util.List;
import lombok.RequiredArgsConstructor;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/api/customers")
@RequiredArgsConstructor
public class CustomerController {

    private final CustomerRepository customerRepository;
    private final CreditAssessmentService creditAssessmentService;

    @PostMapping
    public ResponseEntity<Customer> createCustomer(@RequestBody Customer customer) {
        Customer saved = customerRepository.save(customer);
        return ResponseEntity.status(HttpStatus.CREATED).body(saved);
    }

    @GetMapping("/{id}")
    public ResponseEntity<Customer> getCustomer(@PathVariable Long id) {
        return customerRepository.findById(id)
                .map(ResponseEntity::ok)
                .orElseGet(() -> ResponseEntity.notFound().build());
    }

    @PostMapping("/{id}/assess")
    public ResponseEntity<CreditAssessment> assessCustomer(@PathVariable Long id) {
        if (!customerRepository.existsById(id)) {
            return ResponseEntity.notFound().build();
        }
        CreditAssessment assessment = creditAssessmentService.assessCustomer(id);
        return ResponseEntity.ok(assessment);
    }

    @GetMapping("/{id}/assessments")
    public ResponseEntity<List<CreditAssessment>> getAssessments(@PathVariable Long id) {
        if (!customerRepository.existsById(id)) {
            return ResponseEntity.notFound().build();
        }
        List<CreditAssessment> assessments = creditAssessmentService.getAssessmentsByCustomerId(id);
        return ResponseEntity.ok(assessments);
    }
}
