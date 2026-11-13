# sql

**Prompt**

Tables: orders(id, customer_id, total, created_at) and customers(id, name). Write one SQL query that returns each customer's name and the total of their orders in 2024, highest first, including customers with no orders (total 0).

**Answer** (34 s)

 To achieve the desired result, you can use a combination of a LEFT JOIN to ensure that all customers are included, even those with no orders, and a GROUP BY clause to aggregate the orders by customer. Here's the SQL query that accomplishes this:

```sql
SELECT 
    c.name, 
    COALESCE(SUM(o.total), 0) AS total_orders
FROM 
    customers c
LEFT JOIN 
    orders o ON c.id = o.customer_id AND YEAR(o.created_at) = 2024
GROUP BY 
    c.id, c.name
ORDER BY 
    total_orders DESC;
```

### Explanation:
1. **SELECT**: We select the customer's name and the sum of their orders. We use `COALESCE` to handle cases where a customer has no orders, ensuring that the total is `0` instead of `NULL`.

2. **FROM customers c**: We start by specifying the `customers` table as `c`.

3. **LEFT JOIN orders o ON c.id = o.customer_id AND YEAR(o.created_at) = 2024**: We perform a LEFT JOIN with the `orders` table to include all customers, even those without orders. The condition `YEAR(o.created_at) = 2024` ensures that we only consider orders from the year 2024.

4. **GROUP BY c.id, c.name**: We group the results by customer ID and name to aggregate orders per customer.

5. **ORDER BY total_orders DESC**: Finally, we order the results by the total amount of orders in descending order.

This query will return a list of customers along with the total value of their orders in 2024, sorted from highest to lowest total. Customers with no orders will have a total of `0`.
