from price import final_price

assert final_price(100, False) == 100
assert final_price(100, True) == 90        # 会员 9 折
assert final_price(100, True, coupon=10) == 80
assert final_price(5, False, coupon=10) == 0
print("全部测试通过")
