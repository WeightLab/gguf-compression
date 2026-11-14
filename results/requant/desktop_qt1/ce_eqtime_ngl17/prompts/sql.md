# sql

**Prompt**

Tables: orders(id, customer_id, total, created_at) and customers(id, name). Write one SQL query that returns each customer's name and the total of their orders in 2024, highest first, including customers with no orders (total 0).

**Answer** (104 s)

To achieve this, you can use a `LEFT JOIN` between the `customers` and `orders` tables. You will also need to filter the orders to include only those from the year 2024. Finally, you will group the results by customer and calculate the total order amount for each customer. Here is the SQL query that accomplishes this:

```sql
SELECT 
    c.name AS customer_name,
    COALESCE(SUM(o.total), 0) AS total_orders_2024
FROM 
    customers c
LEFT JOIN 
    orders o ON c.id = o.customer_id AND YEAR(o.created_at) = 2024
GROUP BY 
    c.id, c.name
ORDER BY 
    total_orders_2024 DESC;
```

### Explanation:
- **`LEFT JOIN`**: This ensures that all customers are included in the result, even if they have no orders.
- **`YEAR(o.created_at) = 2024`**: Filters the orders to include only those created in the year 2024.
- **`COALESCE(SUM(o.total), 0)`**: Calculates the total order amount for each customer. If a customer has no orders, `SUM(o.total)` will be `NULL`, so `COALESCE` is used to return `0` instead.
- **`GROUP BY c.id, c.name`**: Groups the results by customer to calculate the total order amount for each customer.
- **`ORDER BY total_orders_2024 DESC`**: Orders the results by the total order amount in descending order, so customers with the highest total orders appear first.
