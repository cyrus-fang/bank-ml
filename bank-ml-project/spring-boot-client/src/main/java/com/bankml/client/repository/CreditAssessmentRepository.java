package com.bankml.client.repository;

import com.bankml.client.entity.CreditAssessment;
import java.util.List;
import org.springframework.data.jpa.repository.JpaRepository;

public interface CreditAssessmentRepository extends JpaRepository<CreditAssessment, Long> {

    List<CreditAssessment> findByCustomerIdOrderByAssessedAtDesc(Long customerId);
}
