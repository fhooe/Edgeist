/* C declaration of the flash ECC hook of Stm32H5FlashDriver, for the board's NMI_Handler(). */
#ifndef EDGEIST_PLATFORM_STM32H5_FLASH_NMI_H
#define EDGEIST_PLATFORM_STM32H5_FLASH_NMI_H

#ifdef __cplusplus
extern "C" {
#endif

/* Call from NMI_Handler(). Returns 1 if the NMI was a flash double ECC error (the flag is
   cleared and execution may continue), 0 if the NMI has another cause. */
int stm32h5_flash_nmi_handler(void);

#ifdef __cplusplus
}
#endif

#endif /* EDGEIST_PLATFORM_STM32H5_FLASH_NMI_H */
