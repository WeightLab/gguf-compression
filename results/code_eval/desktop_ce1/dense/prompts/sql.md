# sql

**Prompt**

Tables: orders(id, customer_id, total, created_at) and customers(id, name). Write one SQL query that returns each customer's name and the total of their orders in 2024, highest first, including customers with no orders (total 0).

**Answer** (106 s)

To achieve this, you can use a `LEFT JOIN` between the `customers` and `orders` tables. You will also need to filter the orders to only include those from the year 2024 and use the `SUM` function to calculate the total of each customer's orders. Finally, you will order the results by the total in descending order. Here is the SQL query:

```sql
SELECT 
    c.name AS customer_name,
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
- **`LEFT JOIN`**: This ensures that all customers are included in the result, even if they have no orders in 2024.
- **`YEAR(o.created_at) = 2024`**: This filters the orders to only include those created in the year 2024.
- **`COALESCE(SUM(o.total), 0)`**: This calculates the total of the orders for each customer. If a customer has no orders, `SUM(o.total)` will be `NULL`, so `COALESCE` is used to return `0` instead.
- **`GROUP BY c.id, c.name`**: This groups the results by customer, so the sum of orders is calculated for each customer.
- **`ORDER BY total_orders DESC`**: This orders the results by the total of orders in descending order, so customers with the highest total orders appear first.
