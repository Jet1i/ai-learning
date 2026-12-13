"""小店的价格计算"""
MEMBER_DISCOUNT = 0.9   # 会员 9 折


def final_price(price, is_member, coupon=0):
    """商品最终价格：会员先打折，再减优惠券，最低 0 元"""
    p = price * MEMBER_DISCOUNT if is_member else price
    return max(round(p - coupon, 2), 0)
