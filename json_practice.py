
import json

# 1. 定义员工数据
employees = [
    {
        "name": "Alice",
        "age": 25,
        "department": "IT"
    },
    {
        "name": "Bob",
        "age": 28,
        "department": "HR"
    },
    {
        "name": "Charlie",
        "age": 30,
        "department": "IT"
    }
]

# 2. 将员工数据写入 JSON 文件
with open("employees.json", "w", encoding="utf-8") as file:
    json.dump(employees, file, ensure_ascii=False, indent=4)

print("员工数据保存成功！")

# 3. 从 JSON 文件读取员工数据
with open("employees.json", "r", encoding="utf-8") as file:
    loaded_employees = json.load(file)

print("\n读取到的员工数据：")
print(loaded_employees)

# 4. 遍历员工数据
print("\n员工信息：")

for employee in loaded_employees:
    print(
        f"姓名：{employee['name']}，"
        f"年龄：{employee['age']}，"
        f"部门：{employee['department']}"
    )
