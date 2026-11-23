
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


def show_employees():
    """显示所有员工"""

    for employee in employees:
        print(
            employee["name"],
            employee["age"],
            employee["department"]
        )


def add_employee():
    """添加员工"""

    name = input("请输入员工姓名：").strip()

    if not name:
        print("姓名不能为空！")
        return

    for employee in employees:
        if employee["name"].lower() == name.lower():
            print("该员工已经存在！")
            return

    try:
        age = int(input("请输入员工年龄："))

        if age <= 0:
            print("年龄必须大于 0！")
            return

    except ValueError:
        print("年龄必须输入数字！")
        return

    department = input("请输入员工部门：").strip()

    if not department:
        print("部门不能为空！")
        return

    employee = {
        "name": name,
        "age": age,
        "department": department
    }

    employees.append(employee)

    print("员工添加成功！")


def find_employee():
    """根据姓名查询员工"""

    name = input("请输入要查询的姓名：").strip()

    for employee in employees:

        if employee["name"] == name:
            print("查询结果：", employee)
            return

    print("没有找到该员工。")


def count_it_employees():
    """统计 IT 部门人数"""

    count = 0

    for employee in employees:

        if employee["department"] == "IT":
            count += 1

    print("IT 部门人数：", count)

def calculate_average_age():
    """统计员工平均年龄"""

    if len(employees) == 0:
        print("目前没有员工数据。")
        return

    total_age = 0

    for employee in employees:
        total_age += employee["age"]

    average_age = total_age / len(employees)

    print("员工平均年龄：", round(average_age, 2))

def delete_employee():
    """根据姓名删除员工"""

    name = input("请输入要删除的员工姓名：").strip()

    for employee in employees:

        if employee["name"] == name:
            employees.remove(employee)
            print("员工删除成功！")
            return

    print("没有找到该员工。")
    
while True:

    print("\n===== 企业员工管理系统 =====")
    print("1. 查看员工")
    print("2. 添加员工")
    print("3. 查询员工")
    print("4. 统计 IT 部门人数")
    print("5. 统计员工平均年龄")
    print("6. 删除员工")
    print("7. 退出系统")

    choice = input("请选择功能：")

    if choice == "1":
        show_employees()

    elif choice == "2":
        add_employee()

    elif choice == "3":
        find_employee()

    elif choice == "4":
        count_it_employees()

    elif choice == "5":
        calculate_average_age()

    elif choice == "6":
        delete_employee()

    elif choice == "7":
        print("程序退出。")
        break

    else:
        print("输入错误，请重新选择。")
